# VaaniGuard

**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** [Full Name]

**Institution & Roll Identifier:** [College Name | Roll Number]

**GitHub Repository Link:** [URL]

**Target Commit Hash:** [Exact 7-to-40 character SHA]

## 1. Problem Definition

An autonomous voice agent makes 100,000 regulated calls a day (collections, investments), too
many for humans to hear. Each must satisfy 22 RBI, DPDP, TRAI, SEBI, conduct and LLM-security
policies. Needed: evidence-backed per-call verdicts, a release gate, drift alarms, and an honest
estimate of the auditor's own misses. A miss harms a customer; a false accusation destroys trust.

## 2. Solution Approach with Use Case

1. Compliance writes policies as linted YAML; verdicts carry its hash.
2. Each call gets FAIL, NEEDS_REVIEW or PASS with policy, turn and redacted evidence.
3. Guard mode vets the agent's next sentence before it is spoken.
4. Reviewers get a reasoned queue; a 500-call stratified sample measures true prevalence.
5. Release managers get canary and drift verdicts.

**Trade-off:** deterministic rules over an LLM judge: explainable, replayable, sub-millisecond,
but vocabulary-bound recall. Weak evidence goes to a human.

## 3. User Interface Design

`make run` writes `out/report.html` (offline): release (hourly rates, canary, CUSUM), quality by
slice, golden-set disagreements, review reasons, auditor audit, performance. Light/dark, a table
under every chart, escaped transcript text. `vaaniguard replay` streams a call live.

## 4. System Architecture & Technical Approach

A call is an event trace eₜ = (speaker, labels ⊆ Σ, tool results); a policy is a temporal
property φ; a verdict decides trace ⊨ φ.

- **Detectors → labels:** Indian-numeral/Hinglish normalisation, NegEx negation, CRM figure
  grounding, PII checksums (Verhoeff, Luhn), customer-time-zone calling hours.
- **Monitors:** Dwyer patterns (LTL3), past-time LTL in O(|φ|) state, 24-hour cross-call
  window; O(1) per event, so batch, streaming and guard share code.
- **Evidence ladder:** an obligation firing after a weaker cue goes to review, not FAIL.
- **Tier-2 router:** frozen weak signals route to review; risk = 1−Π(1−wᵢ).
- **Batch:** process-pool map; keyed reduce for duplicates, conflicts, cross-call rules.
- **Statistics:** Wilson intervals, same-window Beta-Binomial canary, Bernoulli CUSUM with exact
  Markov-chain ARL, Neyman-stratified sampling.

No ML decides verdicts: TF-IDF added zero held-out recall at double the CPU.

## 5. Invariants, Concurrency & Edge Conditions

**Tested invariants:** fail-closed (no exception yields PASS); streaming = batch; side-effect-free
guard; verdicts invariant to worker count, chunking, input order and hash seed;
input = verdicts + quarantined + duplicates; bounded work; redacted PII; monitors match
brute-force LTL oracles.

**Adversarial cases:** truncated JSON, conflicting re-deliveries, 2,001-turn calls, ReDoS
strings, negation ("we never ask for your OTP"), ASR-split numbers, Hinglish, DST/NRI time
zones, Hypothesis-generated feeds.

## 6. Empirical Benchmarks & Performance Metrics

**Environment:** Ryzen 5 5600H (6 cores), 7.4 GB RAM, Python 3.12 (Windows 11, Docker), 8 workers.

**Data:** simulated 20,000-call day (seed 7): 20% held-out phrasing, a regressed release on 30% of
traffic from 14:00 IST, 15 corrupted records.

- **P/R, known / held-out phrasing:** 1.000/1.000, 1.000/0.851
- **P/R, hand-written golden dev (tuned) / final (untouched):** 1.000/0.971, 1.000/0.545
- **Canary:** BLOCK, 10.66% vs 3.30% violating
- **CUSUM (ARL₀ 200k):** alarm 27 min after rollout; baseline silent
- **Prevalence from 500 reviews:** 8.05% [7.46, 8.63]; true 8.06%
- **Throughput (Docker):** 100k calls in 38 s
- **Guard latency:** p50 0.32 ms, p99 < 1 ms
- **Review load:** 9.75% (1.6% known phrasing)

## 7. Trade-Off Analysis & Scalability Limits

- **Precision over recall:** zero false accusations on any test set; R 0.545 on unseen paraphrases.
- **Review is the price:** 42% of held-out-phrasing calls go to humans.
- **Speed vs false alarms:** ARL₀ 200k ≈ one false alarm per two days; expected delay 163 calls.

At 10× (1M calls/day ≈ 12 calls/s), one worker (363 calls/s) suffices. Bottlenecks:
1. Single-process cross-call reduce → partition by customer key.
2. In-memory analysis → streaming columnar aggregates.
3. ~100k reviews/day → an LLM judge pre-labels routed calls; humans promote confirmed patterns into rules.

## 8. AI Assistance Audit Log

**Tool:** Claude Code (Claude Opus 5.5) for code, tests and docs, every change gated by tests and
regression runs. 20 AI-introduced defects were caught (all in `docs/ai-audit-log.md`); three:

1. **CUSUM false alarm by design.** The AI set ARL₀ = 20,000 for a ~17,000-call baseline (≈57%
   false-alarm risk) and fired at 11:48 on a flat rate. Fix: ARL₀ = 200,000 via the exact
   Markov-chain ARL.
2. **Silently dead rule.** The `{gap:N}` macro took one digit, so `{gap:10}` never matched and
   lint stayed silent. Fix: N = 0–99; lint rejects leftover macros.
3. **A fix that regressed.** Counting only content words in the negation window let "can't" in
   "i cant take this anymore i want to end my life" cancel the self-harm label, a CRITICAL
   miss caught when A/B recall fell to 0.9992. Fix: subject pronouns bound negation scope;
   both sentences became tests.
