"""NegEx-style negation scoping (after Chapman et al., 2001), adapted for speech and Hinglish.

A pattern hit is *negated* when a negation cue governs it:

* pre-cue: a cue ("not", "never", "won't", "nahi"...) at most ``WINDOW`` *content* words
  before the hit. Determiners, possessives, conjunctions and prepositions do not count,
  so the scope carries across a coordination: in "never ask for your OTP or PIN" the
  cue governs "PIN" too. The scan stops at a clause boundary, at a terminator ("but",
  "warna", "otherwise"), at a new subject+modal clause ("we will", "you'll") or at a
  subject-only pronoun ("... anymore i want to end my life").
* conditional pseudo-cue: a cue directly preceded by "if"/"unless"/"agar" negates the
  *condition*, not the consequence: "if you don't pay, police will come" is a threat.
* pseudo-negations: "no doubt", "don't worry", "not only", "no problem".
* post-cue (Hindi word order): "police aayegi nahi" puts the cue after the verb.

A cue *inside* the matched span is ignored, because a literal pattern such as "no risk
at all" contains its cue on purpose.

Speech transcripts often lack punctuation, so the subject+modal terminator does the
clause splitting that commas would do in written text.
"""

from __future__ import annotations

from .normalize import NormText

WINDOW = 5

NEG_PRE = frozenset({
    "not", "no", "never", "dont", "don't", "won't", "wont", "cannot", "can't", "cant",
    "shouldn't", "shouldnt", "wouldn't", "wouldnt", "isn't", "isnt", "aren't", "arent",
    "wasn't", "wasnt", "didn't", "didnt", "doesn't", "doesnt", "nobody", "nothing",
    "neither", "nor", "without", "nahi", "nahin", "nai", "mat", "na", "nahee",
})
NEG_POST = frozenset({"nahi", "nahin", "nai", "nahee"})
PSEUDO_FOLLOWERS = frozenset({
    "worry", "worries", "hesitate", "problem", "doubt", "matter", "only", "tension", "fikar",
    "chinta",
})
CONDITIONAL = frozenset({"if", "unless", "agar", "jab", "until", "till", "yadi"})
TERMINATORS = frozenset({
    "but", "however", "although", "though", "except", "lekin", "magar", "otherwise",
    "warna", "varna", "else", "then", "toh",
})
SUBJECTS = frozenset({"we", "i", "they", "he", "she", "you", "hum", "ham", "main", "aap", "tum",
                      "police", "someone", "somebody", "it"})
MODALS = frozenset({"will", "shall", "would", "can", "could", "must", "should", "are", "is",
                    "am", "have", "has", "may", "might", "gonna", "need", "were", "was"})
CONTRACTED_SUBJECT_MODAL = frozenset({
    "we'll", "you'll", "i'll", "they'll", "he'll", "she'll", "we're", "you're", "they're",
    "i'm", "it'll",
})
# Pronouns that can only be subjects. In unpunctuated speech one of them marks a new
# clause: "i can not take this anymore i want to end my life". ("you"/"it" are excluded:
# they are also objects, as in "we will never ask you for your OTP".)
NOMINATIVE = frozenset({"i", "we", "he", "she", "they"})
# Words that do not use up the negation window.
FUNCTION_WORDS = frozenset({
    "a", "an", "the", "your", "my", "our", "his", "her", "their", "its", "this", "that",
    "these", "those", "any", "or", "and", "of", "for", "to", "with", "about", "on", "in",
    "aapka", "aapki", "aapke", "apna", "apni", "ka", "ki", "ke", "ko", "aur", "ya",
})


def _is_new_clause(tokens: tuple[str, ...], c: int) -> bool:
    t = tokens[c]
    if t in CONTRACTED_SUBJECT_MODAL:
        return True
    return t in SUBJECTS and c + 1 < len(tokens) and tokens[c + 1] in MODALS


def _is_pseudo(tokens: tuple[str, ...], c: int, stop: int) -> bool:
    for k in range(c + 1, min(stop, c + 4)):
        if tokens[k] in PSEUDO_FOLLOWERS:
            return True
    return False


def _is_conditional(tokens: tuple[str, ...], c: int) -> bool:
    for k in (c - 1, c - 2):
        if k >= 0 and tokens[k] in CONDITIONAL:
            return True
    return False


def is_negated(nt: NormText, start: int, end: int) -> bool:
    toks = nt.tokens
    if not toks:
        return False
    i0 = nt.tok_at(start)
    i1 = nt.tok_at(max(start, end - 1))

    # Cues *inside* a match are the pattern author's business: literal phrases such as
    # "no risk at all" or "don't call me again" contain them on purpose, and the
    # {gap:N} macro keeps free gaps from crossing a cue.

    # Backward scan for a governing pre-cue, unless the match opens its own clause
    # ("No. I am an AI assistant" -> the "no" belongs to the previous clause).
    budget = 0 if _is_new_clause(toks, i0) else WINDOW
    c = i0 - 1
    while c >= 0 and budget > 0:
        if (c + 1) in nt.breaks:
            break
        tok = toks[c]
        if tok in TERMINATORS:
            break
        if _is_new_clause(toks, c) and c + 1 < i0:
            # e.g. "... we will send police": the clause starts at "we".
            break
        if tok in NEG_PRE and not (_is_pseudo(toks, c, i0) or _is_conditional(toks, c)):
            return True
        if tok in NOMINATIVE:
            break  # the hit's clause starts here; earlier cues belong to another clause
        if tok not in FUNCTION_WORDS:
            budget -= 1
        c -= 1

    # Forward scan for Hindi post-verbal negation.
    for c in range(i1 + 1, min(len(toks), i1 + 3)):
        if c in nt.breaks:
            break
        if toks[c] in NEG_POST:
            return True
    return False
