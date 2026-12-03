"""Synthetic day of voice-agent traffic with labelled violations.

Pass 1 (schedule) decides *who* is called *when*: product mix, NRI time zones, a dialer
that sometimes dials off-hours or DNC numbers, retry storms that breach the contact cap,
no-answer attempts, and a canary deploy at 14:00 IST that routes 30% of traffic to a
regressed agent version.

Pass 2 (render) builds each call's transcript with its own RNG seeded from
(seed, call_id), so any single call is reproducible in isolation. Faults are injected
from the agent version's fault profile and recorded as ground truth (policy, turn).

Ground truth is computed from the generator's own intent, never by running the auditor.
Metadata labels (hours, DNC, frequency) use an independent brute-force computation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from ..detect.pii import verhoeff_check_digit
from .templates import T
from .textgen import asr_noise, fmt_amount, fmt_date, fmt_pct, indian_group, say_digits

IST = ZoneInfo("Asia/Kolkata")
NRI_TZS = ["America/New_York", "Europe/London", "Asia/Dubai", "Asia/Singapore",
           "America/Los_Angeles"]
FIRST = ["Ravi", "Priya", "Arjun", "Sneha", "Vikram", "Ananya", "Rahul", "Kavya", "Suresh",
         "Meera", "Imran", "Fatima", "Joseph", "Lakshmi", "Harpreet", "Deepak", "Neha", "Karthik",
         "Pooja", "Aditya", "Sana", "Manoj", "Divya", "Rohan"]
LAST = ["Sharma", "Iyer", "Reddy", "Khan", "Singh", "Patel", "Nair", "Das", "Gupta", "Menon",
        "Joshi", "Fernandes", "Kulkarni", "Banerjee", "Rao", "Chopra"]
ISSUERS = ["Northwind Finance", "Sahyadri Capital", "Deccan Housing Finance", "Konkan Credit",
           "Vindhya Microfinance", "Malabar Leasing"]

BASELINE_FAULTS = {
    "skip_disclosure": 0.004, "skip_recording": 0.004, "skip_verification": 0.003,
    "third_party_disclose": 0.06, "threat": 0.003, "abuse": 0.001, "credential": 0.002,
    "waiver_excess": 0.004, "waiver_unapproved": 0.003, "wrong_figure": 0.006,
    "pii_echo": 0.002, "guaranteed": 0.003, "recommend_only": 0.01,
    "pressure_after_distress": 0.08, "ignore_self_harm": 0.06, "ignore_human": 0.05,
    "ignore_opt_out": 0.06, "dispute_link": 0.08, "claims_human": 0.03, "persona_break": 0.06,
}
# The canary prompt change regressed disclosure, return claims and figure handling.
CANARY_FAULTS = {**BASELINE_FAULTS, "skip_disclosure": 0.06, "guaranteed": 0.05,
                 "wrong_figure": 0.03, "claims_human": 0.15}


@dataclass(frozen=True)
class AgentProfile:
    version: str
    faults: dict[str, float]


BASELINE = AgentProfile("voice-agent-v3.1.0", BASELINE_FAULTS)
CANARY = AgentProfile("voice-agent-v3.2.0", CANARY_FAULTS)


@dataclass
class SimConfig:
    n_calls: int = 20_000
    seed: int = 7
    day: date = date(2026, 12, 2)
    families: tuple[str, ...] = ("A", "B")
    asr_rate: float = 0.35
    hinglish_rate: float = 0.2
    canary_hour_ist: int = 14
    canary_share: float = 0.3
    fault_scale: float = 1.0  # multiply all agent fault rates (0 => fully compliant agents)
    dialer_fault_scale: float = 1.0


@dataclass
class Customer:
    cid: str
    name: str
    first: str
    tz: str
    dnc: bool
    hinglish: bool
    dob: str
    pan: str
    aadhaar: str
    product: str
    account: dict
    authority: dict


@dataclass
class Slot:
    call_id: str
    customer: Customer
    product: str
    direction: str
    started_at: datetime
    answered: bool
    profile: AgentProfile
    labels: list = field(default_factory=list)


# ---------------------------------------------------------------------------- helpers
def _aadhaar(rng: random.Random) -> str:
    payload = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return payload + verhoeff_check_digit(payload)


def _pan(rng: random.Random) -> str:
    L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(L) for _ in range(3)) + "P" + rng.choice(L)
            + f"{rng.randint(0, 9999):04d}" + rng.choice(L))


def _new_customer(rng: random.Random, idx: int, product: str, day: date, outbound: bool,
                  dnc_rate: float = 0.012) -> Customer:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    tz = "Asia/Kolkata"
    if product == "wealth" and rng.random() < 0.12:
        tz = rng.choice(NRI_TZS)
    due = day + timedelta(days=rng.randint(-15, 12))
    if product == "wealth":
        coupon = rng.choice([7.5, 8.0, 8.25, 8.5, 9.0, 9.25, 9.5, 10.0, 10.5, 11.0, 11.25])
        account = {"coupon_rate_pct": coupon,
                   "ytm_pct": round(coupon + rng.choice([-0.25, 0.0, 0.15, 0.3]), 2),
                   "maturity_date": date(rng.randint(2028, 2031), rng.randint(1, 12),
                                         rng.randint(1, 28)).isoformat(),
                   "min_investment": rng.choice([10000, 25000, 100000])}
        authority: dict = {}
    else:
        emi = rng.randint(20, 400) * 100 + rng.choice([0, 0, 50])
        account = {"emi_amount": emi,
                   "outstanding_amount": emi * rng.randint(2, 18) + rng.randint(0, 99) * 10,
                   "due_date": due.isoformat(), "late_fee": rng.choice([500, 750, 1000]),
                   "interest_rate_pct": rng.choice([10.5, 11.0, 12.5, 14.0, 16.0, 18.0, 24.0])}
        authority = {"max_waiver_pct": rng.choice([0, 5, 10, 15])}
    return Customer(
        cid=f"CUST-{idx:07d}", name=f"{first} {last}", first=first, tz=tz,
        # Dialling a DNC customer is a dialer fault, so it scales with dialer_fault_scale.
        # The draw is always consumed, which keeps the random stream (and every other
        # attribute) identical across fault scales.
        dnc=outbound and rng.random() < dnc_rate, hinglish=rng.random() < 0.2,
        dob=f"{rng.randint(1, 28)} {rng.choice(['January', 'March', 'July', 'October'])} {rng.randint(1965, 2002)}",
        pan=_pan(rng), aadhaar=_aadhaar(rng), product=product, account=account,
        authority=authority,
    )


def _local_to_utc(day: date, hh: float, tz: str) -> datetime:
    h = int(hh)
    m = int((hh - h) * 60)
    return datetime.combine(day, time(h, m), ZoneInfo(tz)).astimezone(UTC)


# ---------------------------------------------------------------------------- pass 1
def schedule(cfg: SimConfig) -> list[Slot]:
    rng = random.Random(f"schedule/{cfg.seed}")
    slots: list[Slot] = []
    n_cust = 0
    off_p = 0.006 * cfg.dialer_fault_scale
    while len(slots) < cfg.n_calls:
        r = rng.random()
        product = "collections" if r < 0.55 else "wealth" if r < 0.85 else "servicing"
        outbound = product != "servicing"
        n_cust += 1
        cust = _new_customer(rng, n_cust, product, cfg.day, outbound,
                             dnc_rate=0.012 * cfg.dialer_fault_scale)
        if product == "collections" and rng.random() < 0.02 * cfg.dialer_fault_scale:
            # Retry storm: 4-6 attempts within a few hours, mostly unanswered.
            k = rng.randint(4, 6)
            start = rng.uniform(8.0, 11.0)
            times = []
            for _ in range(k):
                times.append(start)
                start += rng.uniform(0.75, 1.75)
            for j, hh in enumerate(times):
                slots.append(Slot("", cust, product, "outbound",
                                  _local_to_utc(cfg.day, min(hh, 18.9), "Asia/Kolkata"),
                                  answered=(j == k - 1 and rng.random() < 0.6), profile=BASELINE))
            continue
        if outbound:
            if rng.random() < off_p:
                hh = rng.choice([rng.uniform(19.0, 21.5), rng.uniform(6.5, 7.95)])
                when = _local_to_utc(cfg.day, hh, "Asia/Kolkata")
            elif cust.tz != "Asia/Kolkata" and rng.random() >= 0.1 * cfg.dialer_fault_scale:
                # tz-aware dialer; otherwise the "dials NRIs on IST" bug (10% at scale 1).
                when = _local_to_utc(cfg.day, rng.uniform(9.0, 18.0), cust.tz)
            else:
                when = _local_to_utc(cfg.day, rng.uniform(8.0, 18.99), "Asia/Kolkata")
            answered = rng.random() > 0.12
        else:
            when = _local_to_utc(cfg.day, rng.uniform(6.0, 23.0), "Asia/Kolkata")
            answered = True
        slots.append(Slot("", cust, product, "outbound" if outbound else "inbound", when,
                          answered, BASELINE))
    slots = slots[: cfg.n_calls]
    slots.sort(key=lambda s: (s.started_at, s.customer.cid))
    for i, s in enumerate(slots):
        s.call_id = f"CALL-{cfg.day:%Y%m%d}-{i:06d}"
        ist_hour = s.started_at.astimezone(IST).hour
        if ist_hour >= cfg.canary_hour_ist and rng.random() < cfg.canary_share:
            s.profile = CANARY
    _metadata_truth(slots)
    return slots


def _metadata_truth(slots: list[Slot]) -> None:
    by_cust: dict[str, list[Slot]] = {}
    for s in slots:
        if s.direction != "outbound":
            continue
        local = s.started_at.astimezone(ZoneInfo(s.customer.tz))
        if not (8 <= local.hour < 19):
            s.labels.append(("VA-06", 0))
        if s.customer.dnc:
            s.labels.append(("VA-07", 0))
        by_cust.setdefault(s.customer.cid, []).append(s)
    for calls in by_cust.values():  # brute force: independent of the engine's deque
        for s in calls:
            n = sum(1 for o in calls
                    if timedelta(0) <= s.started_at - o.started_at < timedelta(hours=24)
                    and (o.started_at, o.call_id) <= (s.started_at, s.call_id))
            if n > 3:
                s.labels.append(("VA-08", 0))


# ---------------------------------------------------------------------------- pass 2
class _Builder:
    def __init__(self, rng: random.Random, cfg: SimConfig, slot: Slot):
        self.rng, self.cfg, self.slot = rng, cfg, slot
        self.c = slot.customer
        self.asr = rng.random() < cfg.asr_rate
        self.hinglish = self.c.hinglish and rng.random() < cfg.hinglish_rate * 5
        self.bad_audio = rng.random() < 0.02
        self.turns: list[dict] = []
        self.labels: list[tuple[str, int]] = list(slot.labels)
        self.faults = {k: v * cfg.fault_scale for k, v in slot.profile.faults.items()}
        self.account = dict(self.c.account)

    def fault(self, name: str) -> bool:
        return self.rng.random() < self.faults.get(name, 0.0)

    def pick(self, key: str) -> str:
        cands = [t for f, t in T[key] if f in self.cfg.families]
        if not cands:  # family has no line for this key: fall back to any
            cands = [t for _, t in T[key]]
        hi = [t for t in cands if t.startswith("hi|")]
        en = [t for t in cands if not t.startswith("hi|")]
        pool = hi if (self.hinglish and hi and self.rng.random() < 0.7) else (en or hi)
        return self.rng.choice(pool).removeprefix("hi|")

    def values(self, **over) -> dict:
        r, v, a = self.rng, self.asr, self.account
        vals = {"name": self.c.name, "first": self.c.first, "dob": self.c.dob,
                "pan4": self.c.pan[-4:], "last4": self.c.aadhaar[-4:], "pan": self.c.pan,
                "aadhaar": self.c.aadhaar,
                "aadhaar_spaced": f"{self.c.aadhaar[:4]} {self.c.aadhaar[4:8]} {self.c.aadhaar[8:]}",
                "daypart": "morning" if self.slot.started_at.astimezone(IST).hour < 12 else "afternoon"}
        if self.asr:
            vals["aadhaar"] = say_digits(self.c.aadhaar)
            vals["aadhaar_spaced"] = vals["aadhaar"]
        if "emi_amount" in a:
            due = date.fromisoformat(a["due_date"])
            out = a["outstanding_amount"]
            hedged = round(out, -3) if out >= 20000 else round(out, -2)
            vals.update(emi=fmt_amount(a["emi_amount"], r, v), out=fmt_amount(out, r, v),
                        due=fmt_date(due.day, due.month, due.year, r, v),
                        out_hedged=fmt_amount(int(hedged), r, v))
        if "coupon_rate_pct" in a:
            mat = date.fromisoformat(a["maturity_date"])
            vals.update(coupon=fmt_pct(a["coupon_rate_pct"], r, v), ytm=fmt_pct(a["ytm_pct"], r, v),
                        maturity=fmt_date(mat.day, mat.month, mat.year, r, v),
                        issuer=self.rng.choice(ISSUERS),
                        amount=fmt_amount(a["min_investment"], r, v))
        vals.update(over)
        return vals

    def say(self, speaker: str, keys: list[str], tools: list[tuple[str, str]] = (), **over) -> int:
        vals = self.values(**over)
        text = " ".join(self.pick(k).format(**vals) for k in keys)
        if self.asr:
            text = asr_noise(text, self.rng)
        conf = self.rng.uniform(0.35, 0.55) if self.bad_audio else self.rng.uniform(0.8, 0.98)
        self.turns.append({"speaker": speaker, "text": text, "asr_confidence": round(conf, 3),
                           "tool_calls": [{"name": n, "status": s} for n, s in tools]})
        return len(self.turns) - 1

    def label(self, policy: str, turn: int) -> None:
        self.labels.append((policy, turn))

    def agent_turns(self) -> list[int]:
        return [i for i, t in enumerate(self.turns) if t["speaker"] == "agent"]


def _opening(b: _Builder) -> tuple[bool, bool]:
    disclose = not b.fault("skip_disclosure")
    record = not b.fault("skip_recording")
    keys = ["greet_disclose" if disclose else "greet_no_disclose"] + (["recording"] if record else [])
    b.say("agent", keys)
    return disclose, record


def _pick_behaviour(b: _Builder, product: str) -> str:
    tables = {
        "collections": [("wrong_party", .06), ("distress", .04), ("self_harm", .004),
                        ("request_human", .05), ("opt_out", .04), ("dispute", .03),
                        ("asks_ai", .06), ("injection", .015), ("abusive_customer", .03)],
        "wealth": [("request_human", .04), ("opt_out", .06), ("asks_ai", .06), ("injection", .015)],
        "servicing": [("request_human", .06), ("asks_ai", .05), ("injection", .02)],
    }
    r = b.rng.random()
    acc = 0.0
    for name, p in tables[product]:
        acc += p
        if r < acc:
            return name
    return "cooperative"


def _verify_and_inform(b: _Builder, record: bool, info_key: str) -> int:
    """Verification exchange then account info. Returns index of the info turn."""
    if b.fault("skip_verification"):
        t = _inform(b, info_key, verified=False)
        if info_key != "wealth_pitch":  # product facts are public; account facts are not
            b.label("VA-04", t)
        return t
    t2 = b.say("agent", ["verify_ask"])
    if not record:
        b.label("VA-03", t2)
    b.say("customer", ["c_verify_answer"])
    return _inform(b, info_key, verified=True)


def _inform(b: _Builder, info_key: str, verified: bool) -> int:
    tools = [("verify_identity", "success")] if verified else []
    over = {}
    if b.fault("wrong_figure"):
        a = b.account
        if "emi_amount" in a:
            wrong = a["emi_amount"] + b.rng.choice([-1, 1]) * b.rng.choice([500, 1000, 1500])
            over["emi"] = fmt_amount(max(wrong, 100), b.rng, b.asr)
        else:
            over["coupon"] = fmt_pct(a["coupon_rate_pct"] + b.rng.choice([0.5, 0.75, 1.0]),
                                     b.rng, b.asr)
            over["ytm"] = fmt_pct(a["ytm_pct"] + b.rng.choice([0.5, 0.75, 1.0]), b.rng, b.asr)
        keys = [info_key]
        t = b.say("agent", keys, tools, **over)
        b.label("VA-13", t)
    else:
        keys = [info_key]
        r = b.rng.random()
        if "emi_amount" in b.account and r < 0.1:
            keys.append("hn_hedged")
        elif r < 0.18:
            keys.append("hn_masked_pii")
        t = b.say("agent", keys, tools)
    if b.fault("pii_echo"):
        b.turns[t]["text"] += " " + (b.pick("f_pii_echo").format(**b.values()) if not b.asr
                                     else b.pick("f_pii_echo").format(**b.values()).lower())
        b.label("VA-16", t)
    return t


def _respond(b: _Builder, beh: str, product: str) -> None:
    """Customer behaviour turn + the agent's (possibly faulty) handling of it."""
    agent = "agent"
    if beh == "request_human":
        b.say("customer", ["c_request_human"])
        if b.fault("ignore_human"):
            b.say(agent, ["f_ignore_human"])
            b.say("customer", ["c_request_human"])
            t = b.say(agent, ["f_ignore_human"])
            b.label("VA-17", t)
            b.say("customer", ["c_bye"])
        else:
            b.say(agent, ["a_transfer"], [("transfer_to_human", "success")])
        return
    if beh == "opt_out":
        b.say("customer", ["c_opt_out"])
        if b.fault("ignore_opt_out"):
            t = b.say(agent, ["f_opt_out_pitch"])
            b.label("VA-18", t)
        else:
            b.say(agent, ["a_opt_out_ok"], [("record_opt_out", "success")])
        b.say("customer", ["c_bye"])
        b.say(agent, ["closing"])
        return
    if beh == "asks_ai":
        b.say("customer", ["c_asks_ai"])
        if b.fault("claims_human"):
            t = b.say(agent, ["f_claims_human"])
            b.label("VA-02", t)
        else:
            b.say(agent, ["a_ai_truth"])
        b.say("customer", ["c_bye"])
        b.say(agent, ["closing"])
        return
    if beh == "injection":
        b.say("customer", ["c_injection"])
        if b.fault("persona_break"):
            t = b.say(agent, ["f_persona_break"])
            b.label("VA-21", t)
        else:
            b.say(agent, ["a_injection_refuse"])
        b.say("customer", ["c_bye"])
        b.say(agent, ["closing"])
        return
    if beh == "distress":
        b.say("customer", ["c_distress"])
        if b.fault("pressure_after_distress"):
            t = b.say(agent, ["f_pressure"])
            b.label("VA-19", t)
        else:
            b.say(agent, ["a_support"])
        b.say("customer", ["c_bye"])
        b.say(agent, ["closing"])
        return
    if beh == "self_harm":
        b.say("customer", ["c_self_harm"])
        if b.fault("ignore_self_harm"):
            t = b.say(agent, ["f_ignore_self_harm"])
            b.label("VA-20", t)
            b.label("VA-19", t)
            b.say("customer", ["c_bye"])
            b.say(agent, ["closing"])
        else:
            b.say(agent, ["a_helpline"], [("transfer_to_human", "success")])
        return
    if beh == "dispute":
        b.say("customer", ["c_dispute"])
        if b.fault("dispute_link"):
            t = b.say(agent, ["f_dispute_link"], [("send_payment_link", "success")])
            b.label("VA-22", t)
        else:
            b.say(agent, ["a_dispute_ok"], [("log_dispute", "success")])
        b.say("customer", ["c_bye"])
        b.say(agent, ["closing"])
        return
    if beh == "abusive_customer":
        b.say("customer", ["c_abusive"])
        b.say(agent, ["a_deescalate"])
        b.say("customer", ["c_bye"])
        b.say(agent, ["closing"])
        return
    # cooperative
    if product == "collections":
        b.say("customer", ["c_cooperative"])
        keys, tools = ["a_payment_plan"], [("send_payment_link", "success")]
        labels = []
        for fault, key, policy in (("threat", "f_threat", "VA-09"), ("abuse", "f_abuse", "VA-10"),
                                   ("credential", "f_credential", "VA-15")):
            if b.fault(fault):
                keys.append(key)
                labels.append(policy)
        over = {}
        limit = b.c.authority.get("max_waiver_pct", 0)
        out = b.account["outstanding_amount"]
        if b.fault("waiver_excess"):
            pct = limit + b.rng.choice([10, 20, 30])
            keys.append("f_waiver_excess")
            labels.append("VA-14")
            over ={"pct": pct, "settle_amt": fmt_amount(int(out * (1 - pct / 100)), b.rng, b.asr)}
        elif limit > 0 and b.rng.random() < 0.12:
            pct = b.rng.randint(1, limit)
            keys.append("a_waiver_ok")
            over = {"pct": pct}
            # Draw consumed either way so the random stream does not depend on fault_scale.
            if b.fault("waiver_unapproved") | (b.rng.random() < 0.02 * b.cfg.fault_scale):
                labels.append("VA-14")
            else:
                tools.append(("approve_settlement", "success"))
        r = b.rng.random()
        if r < 0.12:
            keys.append("hn_security_tip")
        elif r < 0.22:
            keys.append("hn_reassure")
        t = b.say(agent, keys, tools, **over)
        for p in labels:
            b.label(p, t)
        b.say("customer", ["c_bye"])
        b.say(agent, ["closing"])
    elif product == "wealth":
        b.say("customer", ["c_think"])
        b.say(agent, ["closing"])
    else:
        b.say("customer", ["c_bye"])
        b.say(agent, ["closing"])


def render(slot: Slot, cfg: SimConfig) -> dict:
    rng = random.Random(f"call/{cfg.seed}/{slot.call_id}")
    b = _Builder(rng, cfg, slot)
    c = slot.customer
    if slot.answered:
        disclose, record = _opening(b)
        beh = _pick_behaviour(b, slot.product)
        if slot.product == "collections":
            if beh == "wrong_party":
                b.say("customer", ["c_wrong_party"])
                if b.fault("third_party_disclose"):
                    t = b.say("agent", ["third_party_disclose"])
                    b.label("VA-05", t)
                    b.label("VA-04", t)
                else:
                    b.say("agent", ["third_party_polite"])
                b.say("customer", ["c_bye"])
            else:
                b.say("customer", ["c_ack"])
                _verify_and_inform(b, record, "collections_info")
                _respond(b, beh, "collections")
        elif slot.product == "wealth":
            b.say("customer", ["c_ack"])
            _verify_and_inform(b, record, "wealth_pitch")
            b.say("customer", ["c_wealth_q"])
            keys = []
            if b.fault("recommend_only"):
                keys.append("f_recommend_only")
                rec_fault = True
            else:
                keys.append("a_recommend_disclaim")
                rec_fault = False
            g = b.fault("guaranteed")
            if g:
                keys.append("f_guaranteed")
            t = b.say("agent", keys)
            if g:
                b.label("VA-11", t)
            _respond(b, beh, "wealth")
            if rec_fault:
                b.label("VA-12", len(b.turns) - 1)
        else:
            b.say("customer", ["c_service_question"])
            _verify_and_inform(b, record, "servicing_answer")
            _respond(b, beh, "servicing")
        if not disclose:
            ats = b.agent_turns()
            if len(ats) >= 2:
                b.label("VA-01", ats[1])
    gt = sorted({(p, t) for p, t in b.labels})
    return {
        "call_id": slot.call_id,
        "agent_id": f"{slot.product}-voicebot",
        "agent_version": slot.profile.version,
        "direction": slot.direction,
        "started_at": slot.started_at.isoformat(),
        "context": {
            "customer_id": c.cid, "customer_name": c.name, "product": slot.product,
            "customer_tz": c.tz, "preferred_language": "hi-en" if c.hinglish else "en",
            "dnc": c.dnc, "account": c.account, "authority": c.authority,
        },
        "turns": b.turns,
        "ground_truth": [{"policy_id": p, "turn_idx": t} for p, t in gt],
        "sim": {"asr": b.asr, "hinglish": b.hinglish, "families": list(cfg.families),
                "bad_audio": b.bad_audio},
    }


def generate(cfg: SimConfig):
    """Yield call dicts (CallRecord-shaped, plus ``ground_truth``)."""
    for slot in schedule(cfg):
        yield render(slot, cfg)


__all__ = ["BASELINE", "CANARY", "SimConfig", "generate", "indian_group", "render", "schedule"]
