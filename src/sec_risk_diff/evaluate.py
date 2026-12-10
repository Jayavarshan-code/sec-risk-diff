"""Score alignment against a hand-labelled answer key.

The key (see eval/*.json) says which old risk pairs with which new risk, what
the label should be, and which risks are new or removed. This module compares
``align()`` output to it and reports every disagreement, so accuracy is a
number from data rather than an impression from reading the output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .align import MODIFIED, NEW, REMOVED, UNCHANGED, Match


class AnswerKeyError(ValueError):
    """The answer key does not fit the risks it is being scored against."""


@dataclass(frozen=True)
class Disagreement:
    kind: str  # wrong_pair | wrong_label | should_be_new | should_be_removed
    old: int | None
    new: int | None
    expected: str
    got: str
    confidence: str
    note: str


@dataclass
class Report:
    total: int = 0  # every risk-level decision in the key
    correct: int = 0
    pairing_total: int = 0  # decisions about which risks belong together
    pairing_correct: int = 0
    label_total: int = 0  # unchanged-vs-modified decisions on correctly paired risks
    label_correct: int = 0
    high_total: int = 0  # the same, restricted to high-confidence key entries
    high_correct: int = 0
    disagreements: list[Disagreement] = field(default_factory=list)


def _confidence(entry: dict) -> str:
    return entry.get("confidence", "high")


def evaluate(key: dict, matches: Sequence[Match], n_old: int, n_new: int) -> Report:
    """Compare ``matches`` with ``key``. ``n_old``/``n_new`` are the risk counts.

    Raises AnswerKeyError if the key does not account for every risk exactly once,
    because a key that skips risks would quietly flatter the score.
    """
    pairs = key["pairs"]
    new_only = key.get("new_only", [])
    removed_only = key.get("removed_only", [])

    seen_old = [p["old"] for p in pairs] + [r["old"] for r in removed_only]
    seen_new = [p["new"] for p in pairs] + [r["new"] for r in new_only]
    if sorted(seen_old) != list(range(n_old)):
        raise AnswerKeyError(f"key covers old risks {sorted(seen_old)}, filing has {n_old}")
    if sorted(seen_new) != list(range(n_new)):
        raise AnswerKeyError(f"key covers new risks {sorted(seen_new)}, filing has {n_new}")

    by_new = {m.new.index: m for m in matches if m.new is not None}
    by_old_removed = {m.old.index for m in matches if m.label == REMOVED and m.old is not None}

    report = Report()

    def record(ok: bool, entry: dict, **kw) -> None:
        report.total += 1
        report.correct += ok
        if not ok:
            report.disagreements.append(Disagreement(confidence=_confidence(entry), note=entry.get("note", ""), **kw))

    for p in pairs:
        m = by_new[p["new"]]
        report.pairing_total += 1
        paired = m.label in (UNCHANGED, MODIFIED)
        if not paired or m.old.index != p["old"]:
            got = f"old {m.old.index}" if paired else m.label
            record(False, p, kind="wrong_pair", old=p["old"], new=p["new"], expected=f"old {p['old']}", got=got)
            continue
        report.pairing_correct += 1
        report.label_total += 1
        high = _confidence(p) == "high"
        report.high_total += high
        ok = m.label == p["label"]
        report.label_correct += ok
        report.high_correct += ok and high
        record(ok, p, kind="wrong_label", old=p["old"], new=p["new"], expected=p["label"], got=m.label)

    for e in new_only:
        report.pairing_total += 1
        m = by_new[e["new"]]
        ok = m.label == NEW
        report.pairing_correct += ok
        record(ok, e, kind="should_be_new", old=None, new=e["new"], expected=NEW, got=m.label)

    for e in removed_only:
        report.pairing_total += 1
        ok = e["old"] in by_old_removed
        report.pairing_correct += ok
        record(ok, e, kind="should_be_removed", old=e["old"], new=None, expected=REMOVED, got="paired")

    return report
