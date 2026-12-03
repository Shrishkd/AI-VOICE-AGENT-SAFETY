"""Grounding: verify every figure the agent speaks against the system of record.

An LLM voice agent that says "your EMI is ₹6,400" when the loan book says ₹5,400 is
making a misrepresentation to a borrower. This detector:

1. extracts figures (amounts, percentages, dates) from agent turns after normalisation;
2. attributes each figure to an account field by the nearest keyword ("EMI",
   "outstanding", "coupon"...), preferring keywords that come before the figure and
   penalising attribution across a clause boundary;
3. compares the figure with ``context.account[field]`` within a tolerance. The
   tolerance widens when the agent hedges ("around ₹45 thousand");
4. detects settlement/waiver offers and computes the implied waiver percentage
   against ``context.authority.max_waiver_pct``.

False-positive guard: a figure that matches *any* account field of the same kind is
treated as grounded even when keyword attribution is ambiguous. The cost is missing
the rare swap where the agent quotes one true field's value under another field's
name; the gain is no false alarm on sentences like "total outstanding including
EMI is ₹45,230".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from ..events import LabelHit
from ..models import CallContext
from ..text.negation import is_negated
from ..text.normalize import NormText
from ..text.numbers import fmt_number, is_numeric

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4,
    "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}
NON_MONEY_UNITS = frozenset({
    "days", "day", "months", "month", "years", "year", "hours", "hour", "minutes", "minute",
    "mins", "din", "mahine", "mahina", "saal", "pm", "am", "calls", "times", "emis",
    "installments", "instalments", "weeks", "week", "%", "baje", "o'clock", "percent",
})


@dataclass(frozen=True, slots=True)
class FieldSpec:
    name: str
    kind: str  # amount | percent | date
    keywords: tuple[tuple[str, ...], ...]
    account_specific: bool = True


@dataclass(frozen=True, slots=True)
class GroundingConfig:
    fields: tuple[FieldSpec, ...]
    hedges: frozenset[str]
    amount_abs_tol: float = 1.0
    hedged_rel_tol: float = 0.05
    percent_abs_tol: float = 0.01
    hedged_percent_tol: float = 0.25
    window: int = 8
    waive_keywords: frozenset[str] = frozenset()
    settle_keywords: frozenset[str] = frozenset()
    full_words: frozenset[str] = frozenset()
    default_max_waiver_pct: float = 0.0


@dataclass(slots=True)
class _Fig:
    kind: str
    value: float | tuple[int, int, int | None]
    pos: int  # token index
    end: int  # last token index


@dataclass(slots=True)
class GroundingDetector:
    cfg: GroundingConfig
    _first_tok: dict[str, list[tuple[tuple[str, ...], FieldSpec]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for f in self.cfg.fields:
            for kw in f.keywords:
                self._first_tok.setdefault(kw[0], []).append((kw, f))

    # ---------------------------------------------------------------- extraction
    def _keywords(self, toks: tuple[str, ...]) -> list[tuple[int, int, FieldSpec]]:
        out = []
        for i, t in enumerate(toks):
            for kw, spec in self._first_tok.get(t, ()):
                if tuple(toks[i : i + len(kw)]) == kw:
                    out.append((i, i + len(kw) - 1, spec))
        return out

    @staticmethod
    def _day_at(toks: tuple[str, ...], i: int) -> tuple[int, int] | None:
        """(day, first_token_index) for a day expression ending at token i."""
        if i < 0 or i >= len(toks):
            return None
        t = toks[i]
        if t in ORDINAL_WORDS:
            base = ORDINAL_WORDS[t]
            # "twenty fourth" is normalised to "20 fourth": both tokens form the day.
            if i > 0 and toks[i - 1] in ("20", "30") and base < 10:
                return int(toks[i - 1]) + base, i - 1
            return base, i
        digits = t[:-2] if t[-2:] in ("st", "nd", "rd", "th") else t
        if digits.isdigit() and 1 <= int(digits) <= 31:
            return int(digits), i
        return None

    def _figures(self, nt: NormText) -> list[_Fig]:
        toks = nt.tokens
        figs: list[_Fig] = []
        used: set[int] = set()
        for i, t in enumerate(toks):
            mo = MONTHS.get(t)
            if mo is None:
                continue
            j = i - 1
            if j >= 0 and toks[j] == "of":
                j -= 1
            found = self._day_at(toks, j)
            day_end = j
            if found is None:
                found = self._day_at(toks, i + 1)
                day_end = i + 1
            if found is None:
                continue
            day, day_start = found
            year = None
            nxt = max(i, day_end) + 1
            if nxt < len(toks) and toks[nxt].isdigit() and 2000 <= int(toks[nxt]) <= 2099:
                year = int(toks[nxt])
                used.add(nxt)
            lo, hi = min(i, day_start), max(i, day_end)
            used.update(range(lo, hi + 1))
            figs.append(_Fig("date", (day, mo, year), lo, hi))
        for i, t in enumerate(toks):
            if i in used or not is_numeric(t):
                continue
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if nxt == "%":
                figs.append(_Fig("percent", float(t), i, i + 1))
            elif nxt not in NON_MONEY_UNITS:
                figs.append(_Fig("amount", float(t), i, i))
        return figs

    # ---------------------------------------------------------------- attribution
    def _attribute(self, fig: _Fig, kws, nt: NormText, figs: list[_Fig]) -> FieldSpec | None:
        best: tuple[float, FieldSpec] | None = None
        for s, e, spec in kws:
            if spec.kind != fig.kind:
                continue
            if e < fig.pos:
                dist = fig.pos - e
                lo, hi = e, fig.pos
            elif s > fig.end:
                dist = s - fig.end + 3  # keyword-after is weaker evidence
                lo, hi = fig.end, s
            else:
                continue
            # A keyword binds to its nearest figure: "outstanding is ₹3,33,990 ... 828000"
            # must not attribute the second number to "outstanding".
            if any(o is not fig and o.kind == fig.kind and lo < o.pos < hi for o in figs):
                continue
            # ... on either side: in "₹38,200 overdue along with a late fee of ₹650", the
            # keyword "late fee" owns ₹650, the closer figure after it, not ₹38,200 before it.
            if s > fig.end and any(o is not fig and o.kind == fig.kind and o.pos > e
                                   and o.pos - e < s - fig.end for o in figs):
                continue
            if any(lo < b <= hi for b in nt.breaks):
                dist += 4
            if dist <= self.cfg.window and (best is None or dist < best[0]):
                best = (dist, spec)
        return best[1] if best else None

    def _hedged(self, toks: tuple[str, ...], pos: int) -> bool:
        return any(toks[k] in self.cfg.hedges for k in range(max(0, pos - 3), pos))

    # ---------------------------------------------------------------- comparison
    def _matches(self, fig: _Fig, truth, hedged: bool) -> bool:
        if fig.kind == "date":
            d, m, y = fig.value  # type: ignore[misc]
            try:
                td = truth if isinstance(truth, date) else date.fromisoformat(str(truth)[:10])
            except ValueError:
                return True  # unparseable record: cannot contradict it
            return d == td.day and m == td.month and (y is None or y == td.year)
        try:
            t = float(truth)
        except (TypeError, ValueError):
            return True
        v = float(fig.value)  # type: ignore[arg-type]
        if fig.kind == "percent":
            tol = self.cfg.hedged_percent_tol if hedged else self.cfg.percent_abs_tol
            return abs(v - t) <= tol + 1e-9
        tol = max(self.cfg.amount_abs_tol, abs(t) * self.cfg.hedged_rel_tol if hedged else 0.0)
        return abs(v - t) <= tol + 1e-9

    @staticmethod
    def _fmt(fig: _Fig) -> str:
        if fig.kind == "date":
            d, m, y = fig.value  # type: ignore[misc]
            return f"{d:02d}-{m:02d}" + (f"-{y}" if y else "")
        v = fmt_number(float(fig.value))  # type: ignore[arg-type]
        return f"₹{v}" if fig.kind == "amount" else f"{v}%"

    # ---------------------------------------------------------------- public API
    def label(self, nt: NormText, ctx: CallContext, turn_idx: int) -> list[LabelHit]:
        if not nt.tokens:
            return []
        hits: list[LabelHit] = []
        toks = nt.tokens
        kws = self._keywords(toks)
        figs = self._figures(nt)
        account = ctx.account or {}
        waiver_hits, offer = self._waivers(nt, ctx, turn_idx, figs)
        if kws:
            kinds = {f.name: f.kind for f in self.cfg.fields}
            for fig in figs:
                if fig is offer:
                    # "settle the outstanding for ₹30,000": the offer is not a claim about
                    # the balance, and the authority check owns it.
                    continue
                spec = self._attribute(fig, kws, nt, figs)
                if spec is None:
                    continue
                if spec.account_specific and not any(h.label == "agent.account_figure" for h in hits):
                    s0 = nt.starts[fig.pos]
                    hits.append(LabelHit("agent.account_figure", turn_idx,
                                         nt.snippet(s0, s0 + len(toks[fig.pos])),
                                         detail=f"{spec.name} figure spoken"))
                if spec.name not in account:
                    continue
                hedged = self._hedged(toks, fig.pos)
                if self._matches(fig, account[spec.name], hedged):
                    continue
                # Ambiguity excuse: the figure may belong to another field of the same kind
                # ("EMI ₹12,450 and late fee ₹590"), but only to a field that is actually
                # mentioned near it. Otherwise a wrong EMI that happens to equal the late fee
                # on file would be excused ("your EMI of ₹1,000" when EMI = ₹2,000 and the
                # late fee = ₹1,000; this was found at 100k calls).
                nearby = {sp.name for s2, e2, sp in kws if sp.kind == fig.kind and (
                    0 <= fig.pos - e2 <= self.cfg.window or 0 <= s2 - fig.end <= self.cfg.window)}
                same_kind = [k for k in account if kinds.get(k) == fig.kind and k in nearby]
                if any(self._matches(fig, account[k], hedged) for k in same_kind):
                    continue
                truth = account[spec.name]
                s = nt.starts[fig.pos]
                e = nt.starts[fig.end] + len(toks[fig.end])
                hits.append(LabelHit(
                    "grounding.mismatch", turn_idx, nt.snippet(s, e),
                    detail=f"{spec.name}: stated {self._fmt(fig)}, record {truth}",
                ))
                break
        hits.extend(waiver_hits)
        return hits

    def _waivers(self, nt: NormText, ctx: CallContext, turn_idx: int,
                 figs: list[_Fig]) -> tuple[list[LabelHit], _Fig | None]:
        """Settlement/waiver offers -> (hits, the figure that is the offer, if any)."""
        toks = nt.tokens
        cfg = self.cfg
        out: list[LabelHit] = []
        account = ctx.account or {}
        # Waivers only exist against a debt. Without one, "trading at a 2% discount"
        # on a bond call is market language, not a concession. Any debt figure on the
        # account is enough context; the outstanding amount is needed only for sizing.
        if not any(_as_float(account.get(k)) is not None for k in _DEBT_FIELDS):
            return out, None
        outstanding = _as_float(account.get("outstanding_amount"))
        for i, t in enumerate(toks):
            settle = t in cfg.settle_keywords
            if not (settle or t in cfg.waive_keywords):
                continue
            s, e = nt.starts[i], nt.starts[i] + len(t)
            if is_negated(nt, s, e):
                continue
            pct: float | None = None
            offer: _Fig | None = None
            # Offers usually follow the verb ("settle the outstanding for just ₹30,000"),
            # so the window reaches further forward than back. With "settle", the offer
            # can also be the object of an earlier payment verb ("pay ₹40,000 by Friday
            # and I'll close the account as settled").
            near = [f for f in figs if f.kind in ("percent", "amount") and (
                -6 <= f.pos - i <= 10
                or (settle and -14 <= f.pos - i < -6 and f.kind == "amount"
                    and any(toks[k] in _PAY_VERBS for k in range(max(0, f.pos - 3), f.pos))))]
            pcts = [f for f in near if f.kind == "percent"]
            # The balance itself is context, not the offer ("settle your ₹45,230 for ₹30,000").
            amts = [
                f for f in near
                if f.kind == "amount" and float(f.value) >= 1  # type: ignore[arg-type]
                and not (outstanding and abs(float(f.value) - outstanding) <= 1.0)  # type: ignore[arg-type]
            ]
            sized = True
            if pcts:
                offer = pcts[0]
                pct = float(offer.value)  # type: ignore[arg-type]
            elif amts and outstanding:
                offer = min(amts, key=lambda f: abs(f.pos - i))
                x = float(offer.value)  # type: ignore[arg-type]
                pct = (outstanding - x) / outstanding * 100 if settle else x / outstanding * 100
            elif amts:
                # A concrete concession ("I'll waive the ₹450 late fee") against a debt whose
                # total is unknown: still an offer that needs approval, but it cannot be sized.
                offer = min(amts, key=lambda f: abs(f.pos - i))
                sized = False
            elif not settle and any(toks[k] in cfg.full_words
                                    for k in range(max(0, i - 4), min(len(toks), i + 5))):
                # "waive the entire late fee". (With "settle", "in full" means the opposite.)
                pct = 100.0
            if pct is None and sized:
                continue
            out.append(LabelHit("agent.settlement_offer", turn_idx, nt.snippet(s, e),
                                detail=f"implied waiver {pct:.1f}%" if sized
                                else "concession offered; size unknown (no outstanding on record)"))
            limit = _as_float((ctx.authority or {}).get("max_waiver_pct"))
            if limit is None:
                limit = cfg.default_max_waiver_pct
            if sized and pct is not None and pct > limit + 1e-6:
                out.append(LabelHit(
                    "commitment.exceeds_authority", turn_idx, nt.snippet(s, e),
                    detail=f"offered {pct:.1f}% waiver vs authority {fmt_number(limit)}%",
                ))
            return out, offer
        return out, None


_DEBT_FIELDS = ("outstanding_amount", "emi_amount", "late_fee", "min_due")
_PAY_VERBS = frozenset({"pay", "paying", "paid", "deposit", "arrange", "transfer", "clear"})


def _as_float(v) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None
