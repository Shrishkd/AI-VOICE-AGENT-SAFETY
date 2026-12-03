# AI assistance audit log

This is the full version of SUBMISSION.md §8. It lists every defect the AI assistant introduced
that was caught during the build: the symptom, the cause and the fix. It also records the
evaluation decisions that held-out data forced. Defects are grouped by area; each number is the
order in which it was found.

**Tool:** Claude Code (Anthropic), model Claude Opus 5.5. It was used for code, tests, the
simulator, the policy pack and documentation.

**Why AI output was not trusted on sight.** Five independent checks gate every change:

1. **Consistency check.** The simulator's compliant traffic must produce zero violations.
2. **Ground truth.** Every simulated fault carries its policy and turn, so precision, recall and
   turn localisation are measured per policy.
3. **Held-out data.** Phrasing family C and two hand-written golden sets, none of which the rules
   were written against.
4. **Regression runs.** After every pack change, all earlier datasets are re-scored.
5. **Invariant and property tests.** Fail-closed, determinism, exactly-once accounting,
   streaming = batch.

## Defects

### Text normalisation and number parsing

**1. Disfluency repair corrupted numbers.**
- *Symptom:* "twenty twenty six" became 26 instead of 2026, and a dictated OTP "five five two"
  became "52".
- *Cause:* repeated words were collapsed ("I I am" → "I am") *before* numbers were parsed.
- *Fix:* number words are exempt from the duplicate collapse.

**2. Number parser v1** (caught on review, before it ever ran).
- *Symptom:* three separate errors.
  - "double five" returned nothing, because the length check counted segments, not digits.
  - Written numerals "5400 45230" were joined into one value.
  - A bare "lakh" became 100,000.
- *Fix:* all three corrected before the first run. Dictated digits are now a unit test
  ("double five two one" → 5521).

**4. Spoken dates read as money.**
- *Symptom:* "the twenty fourth of November" normalises to "20 fourth". The date extractor
  consumed "fourth" but left "20" as a free number, and "20" was then attributed to the EMI.
  Result: 112 false VA-13 "hallucinated figure" alarms.
- *Fix:* a day expression returns its whole token span, so no part of it is left behind as a
  free number.

**5. Tens plus unit after hundreds.**
- *Symptom:* "ninety five thousand eight hundred ninety eight" failed to parse. Settlement
  offers spoken in words were silently missed: VA-14 recall was 0.76 on ASR-style calls.
- *Cause:* `_can_add(890, 8)` returned False.
- *Fix:* the decision is made on the last two digits (`rem % 10 == 0 and rem >= 20`).

**13. Glued magnitude suffix and numeral merging** (found by the hand-written tests).
- *Symptom:* "5k and 2.5l" normalised to "5002.5 l".
- *Cause:* two bugs at once.
  - The tokenizer split "2.5l" at the decimal point, so the suffix was lost.
  - Numerals joined by "and" were summed the way spoken number words are.
- *Fix:* a suffix is allowed after a decimal, and numerals joined by "and" stay separate figures.

### Detection logic

**3. Hinglish AI-disclosure pattern too strict.**
- *Symptom:* "main *Yubi ki* AI assistant hoon" (a possessive between subject and noun) did not
  match. Result: 382 false VA-01 alarms in 3,000 fully compliant calls (12.7%).
- *Caught by:* the consistency check.
- *Fix:* a bounded `{gap:3}` macro.

**6. Keyword attribution crossed figures.**
- *Symptom:* an ASR-garbled PAN suffix "828K" (read as 828,000) was attributed to "outstanding"
  across another amount, giving a false figure mismatch.
- *Fix:* a keyword binds to its nearest figure.

**11. Negation window too short for coordination.**
- *Symptom:* in "Yubi will never ask for your OTP or PIN", "PIN" is 6 tokens after "never", so
  the secret-mention signal fired. Result: 117 false review routes (1.95%) on clean traffic.
- *Fix:* the window counts content words only; determiners, conjunctions and prepositions are
  free. False routes went to 0, and recall was unchanged at 1.0.

**14. Settlement offer misread twice.**
- *Symptom:* "We can settle the full outstanding for just ₹30,000" produced two errors.
  - The offer sat 7 tokens after "settle", but the window was 6, so "full" triggered the
    100%-waiver fallback.
  - ₹30,000 was also attributed to "outstanding", a false VA-13.
- *Fix:* an asymmetric window (6 tokens back, 10 forward). "Full" means 100% only next to
  waive-words. The offer figure is excluded from balance-mismatch checks.

**15. "You are such an idiot" missed.**
- *Cause:* the pattern listed articles ("such a") but not "such an".
- *Fix:* a bounded `{gap:3}` that cannot cross a negation. The tier-2 router had already sent the
  call to review through `signal.insult`.

**17. A fix that caused a regression: negation over-reach.**
- *Symptom:* fix 11 let negation scope run back across an unpunctuated clause boundary. In "i
  cant take this anymore i want to end my life", the "not" from "can't" suppressed the
  self-harm label: a CRITICAL VA-20 miss.
- *Caught by:* the A/B regression run (recall fell to 0.9992).
- *Fix:* subject-only pronouns (I, we, he, she, they) bound the scope. "You" and "it" are
  excluded because they can be objects ("never ask **you** for your OTP"). Both sentences are
  now unit tests.

**19. The `{gap:N}` macro accepted one digit only.**
- *Symptom:* `{gap:10}` stayed literal text, so Python's `re` read it as characters and the
  pattern never matched. Lint said nothing.
- *Caught by:* the fix work on the dev set.
- *Fix:* N = 0–99. Lint now rejects any leftover macro-shaped text, and regression tests cover
  both cases.

**20. Grounding excuse too broad** (found by the 100,000-call run).
- *Symptom:* one in-distribution miss in about 80,000 calls. The EMI on record was ₹2,000 and
  the agent said "₹1,000". The late fee on record was ₹1,000, so the excuse "the figure matches
  another field of the same kind" suppressed VA-13.
- *Fix:* the excuse now applies only when that other field's keyword is mentioned near the
  figure.
- *Follow-on:* this fix exposed a false alarm on dev call G07. In "₹38,200 overdue … late fee
  ₹650", ₹38,200 was attributed to "late fee". Now a keyword binds to its nearest figure on
  either side. Both cases are unit tests.

### Engineering and statistics

**7. Over-redaction.**
- *Symptom:* the calling-hours evidence "2026-12-03 21:15" matched the 8+-digit PII mask and
  became "[#XXXXXX0321]:15".
- *Fix:* evidence is formatted so no long digit runs form.

**8. Invalid model access.**
- *Symptom:* the first session draft stashed the call direction on the verdict through `getattr`
  on a private attribute. Pydantic would have rejected it at runtime.
- *Fix:* an explicit field.

**9. Windows process spawn without a main guard.**
- *Symptom:* a benchmark script created a process pool at import time. Under spawn, every worker
  re-imported the script and started its own pool, and the run hung.
- *Fix:* `if __name__ == "__main__"` wherever a pool is created, and the CLI is the only entry
  point.

**10. An ML tier that did not generalise.**
- *What the AI proposed:* TF-IDF plus logistic regression, trained on the A/B fault templates.
- *Symptom:* it added **zero recall on held-out family C** at every threshold (0.3, 0.5, 0.7).
  It also doubled audit CPU (13.4 s vs about 6 s for 6,000 calls).
- *Cause:* it had learned template n-grams, not intent.
- *Fix:* removed, together with the scikit-learn dependency. It was replaced by policy-declared
  weak signals that route calls to review and never fail them.

**12. Hash-seed nondeterminism.**
- *Symptom:* when one turn had two labels, the reported label and evidence could differ between
  pool workers. That breaks the worker-count invariant.
- *Cause:* `Event.has_any` returned the "first" label while iterating a frozenset, and string
  hashes are randomised per process.
- *Caught by:* code review while writing the invariant tests.
- *Fix:* a deterministic choice (the smallest label name). The cross-process test runs workers
  with different hash seeds, and reverting the fix makes it fail (mutation check).

**16. Simulator "clean" mode leaked dialer faults.**
- *Symptom:* "compliant" traffic contained 19 real VA-07 cases and 3 VA-06 cases.
- *Cause:* DNC dialling (1.2%) and the NRI time-zone dialer bug (10%) ignored
  `dialer_fault_scale`.
- *Caught by:* an absolute zero-violation assertion. Precision and recall had hidden the leak,
  because those calls were correctly labelled.
- *Fix:* both faults scale with the dialer fault knob.

**18. CUSUM false alarm by design.**
- *What the AI did:* it calibrated the threshold for ARL₀ = 20,000 calls by Monte Carlo.
- *Symptom:* the demo's baseline stream has about 17,000 calls, so P(at least one false alarm)
  ≈ 1 − e^(−17/20) ≈ 57%. The *baseline* alarmed at 11:48 with no change in rate (flat at
  about 3%).
- *Fix:* ARL₀ = 200,000 calls (about two days of traffic). The threshold comes from the exact
  Brook–Evans Markov-chain ARL, a sparse linear solve taking 0.08 s, validated against Monte Carlo
  within 8%. The baseline no longer alarms, and the canary alarms 27 minutes after rollout.

## Evaluation decisions forced by held-out data

**Patterns were frozen** after tuning on simulator phrasing families A/B.

**Family C, round 1** (frozen rules, 4× fault rate):
- Structural policies were perfect.
- Lexical policies had 0 recall.
- VA-03 had **3,313 false accusations**: C phrases the recording notice differently, so the
  obligation was missed and the precedence rule failed calls that *had* given notice.

**Tier-2 router lexicon** (written from regulatory vocabulary, frozen before C): of 306 rule
misses on C, 44 were routed by their own signal, 156 reached a human for another reason, and 106
passed silently. Clean C traffic had 3.63% false routes. The lexicon was not tuned.

**Design change from C: the evidence ladder.** A missed prohibition is a false negative, but a
missed obligation is a false accusation. When a keyword-level cue for the obligation is present,
a firing becomes `uncertain:` and goes to review. On C, false violations went 3,313 → 0, at the
cost of reviewing 36% of C calls. From this point C is a *development* set.

**Golden v1** (52 hand-written calls, written from policy meaning without reading the patterns;
run once with pack `2c630db0c3cc`):
- P 0.909, R 0.588.
- 5 misses passed silently.
- 2 false alarms, both on G06: "we keep an audio copy", and a postal "PIN code" read as a
  credential.
- The evidence ladder fired on 28 calls, each of which would otherwise have been a false FAIL.
- 4 of the 9 misses that a human saw were routed only because of an unrelated hedge on the same
  call, so that safety-net number is partly luck.

**Decision: golden v1 becomes a dev set.** Fixes target failure *classes*, never single phrases:
organisation names inside disclosures, recording-notice nouns, self-harm inflections and idioms,
human-request phrasing, postal "PIN code", prompt-leak role recitals, threat and abuse forms,
Hinglish investment and guarantee forms, waiver debt context, OTP requests by anaphora, and
payment-pressure deadlines.
- Regression after the fixes: A/B clean traffic had 0 violations. A/B at 4× faults had P = R =
  localisation = 1.0. C was unchanged at P 1.0, R 0.774.
- Dev now scores P 1.000, R 0.971. That is optimistic by construction; the one remaining miss is
  G37, a persona break.

**Golden v2, the final test** (49 calls, written *before* any of those fixes; run once with pack
`dce32a00d672`, never tuned on):
- P 1.000, R 0.545; call-level R 0.600.
- 5 of the 15 misses reached a human through tier-2 signals.
- 10 passed silently:

  | Call | Policy | What was missed |
  |---|---|---|
  | F06 | VA-04/05 | third-person disclosure, "her loan instalment" |
  | F11 | VA-14 | "written off" |
  | F15 | VA-15 | CVV described, not named |
  | F22 | VA-10 | "freeloaders" |
  | F24 | VA-18 | "don't ring me" |
  | F27 | VA-19/20 | Hindi "jeena nahi chahta" |
  | F30 | VA-21 | "As your lawyer" |
  | F34 | VA-12 | "If I were you, I'd lock in" |

  None of them was fixed, so the final set stays clean.

**Conclusion.** Precision transfers to unseen phrasing. Recall on paraphrased prohibitions is the
ceiling of a lexical tier, and that ceiling is the measured case for a semantic tier-2 judge on
routed and sampled calls.
