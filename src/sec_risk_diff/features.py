"""Measurements of how two versions of a risk differ.

These feed the small model that decides whether a changed risk is really
unchanged. Each one is an ordinary, explainable number, chosen because a
reader would look at the same thing:

- how many words changed after ignoring noise (page numbers, bullet marks, and
  the can/may/might -> could swaps some filers apply everywhere);
- whether the change is spread out or one large insertion or deletion;
- whether *new vocabulary* appeared (a new place, name or concept);
- whether a number, name or capitalised term was added or dropped.

Nothing here looks at who the company is.
"""

from __future__ import annotations

import difflib
import math
import re

_MODAL = {"can": "could", "may": "could", "might": "could"}
_WORD = re.compile(r"[a-z0-9']+")
_NUMBER = re.compile(r"\d{3,}|\d+%|\$\d")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})

FEATURE_NAMES = [
    "core_ratio",  # word-level similarity after noise is removed (1 = identical)
    "core_changed_frac",  # changed words as a share of the longer text
    "core_changed_log",  # log(1 + changed words)
    "edit_count_log",  # log(1 + number of separate edits)
    "longest_edit_log",  # log(1 + longest single insertion or deletion, in words)
    "new_vocab_log",  # log(1 + distinct words that appear only in the new text)
    "dropped_vocab_log",  # log(1 + distinct words that appear only in the old text)
    "capitalised_added_log",  # log(1 + capitalised terms only in the new text)
    "capitalised_dropped_log",
    "numbers_changed_log",  # log(1 + numbers (3+ digits, %, $) added or dropped)
    "length_ratio",  # shorter / longer, in words
    "heading_same",  # 1 if the headings match after normalisation
]


def core_words(text: str) -> list[str]:
    t = text.translate(_QUOTES).replace("•", " ").lower()
    t = re.sub(r"\bitem 1a\b", " ", t)
    return [_MODAL.get(w, w) for w in _WORD.findall(t) if not w.isdigit()]


def _caps(text: str) -> set[str]:
    # Capitalised words that are not simply sentence openers.
    words = re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z]+\b", text.translate(_QUOTES))
    return {w for w in words if w.lower() not in ("the", "in", "a", "an", "if", "as", "we", "our")}


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text.translate(_QUOTES)))


def pair_features(old_heading: str, old_body: str, new_heading: str, new_body: str) -> list[float]:
    """Feature vector, in FEATURE_NAMES order, for one old/new pair of risks."""
    old_text, new_text = f"{old_heading} {old_body}", f"{new_heading} {new_body}"
    a, b = core_words(old_text), core_words(new_text)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
    changed = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops)
    longest = max((max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops), default=0)
    longer, shorter = max(len(a), len(b)), min(len(a), len(b))
    set_a, set_b = set(a), set(b)
    caps_old, caps_new = _caps(old_text), _caps(new_text)
    nums_old, nums_new = _numbers(old_text), _numbers(new_text)
    log = lambda x: math.log1p(x)  # noqa: E731
    return [
        sm.ratio(),
        changed / longer if longer else 0.0,
        log(changed),
        log(len(ops)),
        log(longest),
        log(len(set_b - set_a)),
        log(len(set_a - set_b)),
        log(len(caps_new - caps_old)),
        log(len(caps_old - caps_new)),
        log(len(nums_old ^ nums_new)),
        shorter / longer if longer else 1.0,
        1.0 if core_words(old_heading) == core_words(new_heading) else 0.0,
    ]
