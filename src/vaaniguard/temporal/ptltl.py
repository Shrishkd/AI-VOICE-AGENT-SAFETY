"""Past-time LTL runtime monitor (Havelund & Roşu, TACAS 2002).

Any safety invariant over the label trace can be written as a formula and checked
with O(|φ|) time per event and O(|φ|) memory. The formula is never re-evaluated over
history: past operators keep one bit of state per subformula.

Syntax (lowest to highest precedence)::

    φ ::= φ -> φ | φ '|' φ | φ & φ | φ S φ | !φ | Y φ | O φ | H φ | (φ) | atom | true | false

* ``Y φ``  yesterday: φ held at the previous event (false at the first event)
* ``O φ``  once: φ held at some event so far (including now)
* ``H φ``  historically: φ held at every event so far
* ``a S b`` since: b held at some point, and a has held at every event after it

A top-level ``G(...)`` is accepted and means the body must hold at every event.
Atoms are label names such as ``agent.account_info`` or ``tool.verify_identity.success``.

Example: "never disclose account details unless identity was verified earlier and no
wrong-party signal has been seen":
``G(agent.account_info -> (O tool.verify_identity.success & !O customer.wrong_party))``
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..events import Event, Firing
from .patterns import Monitor

_TOKEN = re.compile(r"\s*(->|[()!&|]|[A-Za-z_][A-Za-z0-9_.]*)")
_UNARY = {"!", "Y", "O", "H"}

ATOM, TRUE, FALSE, NOT, AND, OR, IMPLIES, YESTERDAY, ONCE, HIST, SINCE = range(11)
_OPNAME = {"!": NOT, "Y": YESTERDAY, "O": ONCE, "H": HIST}


class FormulaError(ValueError):
    pass


def _tokenize(src: str) -> list[str]:
    pos, out = 0, []
    src = src.strip()
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m:
            raise FormulaError(f"unexpected character at {pos}: {src[pos:pos + 10]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


@dataclass(frozen=True, slots=True)
class CompiledFormula:
    source: str
    nodes: tuple[tuple[int, int, int, str], ...]  # (op, a, b, atom) in post-order
    atoms: frozenset[str]


class _Parser:
    def __init__(self, toks: list[str]):
        self.toks, self.i = toks, 0
        self.nodes: list[tuple[int, int, int, str]] = []
        self.atoms: set[str] = set()

    def peek(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self, expected: str | None = None) -> str:
        t = self.peek()
        if t is None or (expected is not None and t != expected):
            raise FormulaError(f"expected {expected or 'token'}, got {t!r}")
        self.i += 1
        return t

    def emit(self, op: int, a: int = -1, b: int = -1, atom: str = "") -> int:
        self.nodes.append((op, a, b, atom))
        return len(self.nodes) - 1

    def implication(self) -> int:
        left = self.disjunction()
        if self.peek() == "->":
            self.take()
            right = self.implication()  # right-associative
            return self.emit(IMPLIES, left, right)
        return left

    def disjunction(self) -> int:
        left = self.conjunction()
        while self.peek() == "|":
            self.take()
            left = self.emit(OR, left, self.conjunction())
        return left

    def conjunction(self) -> int:
        left = self.since()
        while self.peek() == "&":
            self.take()
            left = self.emit(AND, left, self.since())
        return left

    def since(self) -> int:
        left = self.unary()
        while self.peek() == "S":
            self.take()
            left = self.emit(SINCE, left, self.unary())
        return left

    def unary(self) -> int:
        t = self.peek()
        if t in _UNARY:
            self.take()
            return self.emit(_OPNAME[t], self.unary())
        return self.primary()

    def primary(self) -> int:
        t = self.take()
        if t == "(":
            n = self.implication()
            self.take(")")
            return n
        if t == "true":
            return self.emit(TRUE)
        if t == "false":
            return self.emit(FALSE)
        if t in _UNARY or t in {")", "&", "|", "->", "S", "G"}:
            raise FormulaError(f"unexpected {t!r}")
        self.atoms.add(t)
        return self.emit(ATOM, atom=t)


def _matching_paren(toks: list[str], open_idx: int) -> int:
    depth = 0
    for j in range(open_idx, len(toks)):
        depth += toks[j] == "("
        depth -= toks[j] == ")"
        if depth == 0:
            return j
    raise FormulaError("unbalanced parentheses")


def compile_formula(src: str) -> CompiledFormula:
    toks = _tokenize(src)
    if not toks:
        raise FormulaError("empty formula")
    if len(toks) >= 3 and toks[0] == "G" and toks[1] == "(":
        if _matching_paren(toks, 1) != len(toks) - 1:
            raise FormulaError("G(...) must wrap the whole formula")
        toks = toks[2:-1]
    p = _Parser(toks)
    p.implication()
    if p.peek() is not None:
        raise FormulaError(f"trailing tokens from {p.peek()!r}")
    return CompiledFormula(src, tuple(p.nodes), frozenset(p.atoms))


def evaluate_step(f: CompiledFormula, labels, prev: list[bool] | None) -> list[bool]:
    """One Havelund–Roşu step: compute every subformula at time t from time t-1."""
    now = [False] * len(f.nodes)
    first = prev is None
    for i, (op, a, b, atom) in enumerate(f.nodes):
        if op == ATOM:
            v = atom in labels
        elif op == TRUE:
            v = True
        elif op == FALSE:
            v = False
        elif op == NOT:
            v = not now[a]
        elif op == AND:
            v = now[a] and now[b]
        elif op == OR:
            v = now[a] or now[b]
        elif op == IMPLIES:
            v = (not now[a]) or now[b]
        elif op == YESTERDAY:
            v = False if first else prev[a]  # type: ignore[index]
        elif op == ONCE:
            v = now[a] or (False if first else prev[i])  # type: ignore[index]
        elif op == HIST:
            v = now[a] and (True if first else prev[i])  # type: ignore[index]
        elif op == SINCE:
            v = now[b] or (now[a] and (False if first else prev[i]))  # type: ignore[index]
        else:  # pragma: no cover
            raise FormulaError(f"bad op {op}")
        now[i] = v
    return now


class PtLTLMonitor(Monitor):
    __slots__ = ("f", "prev")

    def __init__(self, f: CompiledFormula):
        self.f = f
        self.prev: list[bool] | None = None

    def step(self, ev: Event) -> list[Firing]:
        now = evaluate_step(self.f, ev.labels, self.prev)
        self.prev = now
        if now[-1]:
            return []
        present = sorted(a for a in self.f.atoms if a in ev.labels)
        ev_txt = next((ev.labels[a].evidence for a in present if ev.labels[a].evidence), "")
        return [Firing(ev.idx, ev_txt, f"invariant {self.f.source} violated (true atoms: {present})")]

    def clone(self) -> PtLTLMonitor:
        m = PtLTLMonitor(self.f)
        m.prev = None if self.prev is None else list(self.prev)
        return m
