"""Conservative spelling recovery for plain-word HTTP queries."""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein


MINIMUM_QUERY_LENGTH = 4
LONG_QUERY_LENGTH = 6
SHORT_MAX_DISTANCE = 1
LONG_MAX_DISTANCE = 2
FREQUENCY_LEAD_THRESHOLD = 0.75
MAX_SUGGESTIONS = 3


@dataclass(frozen=True)
class SpellingCandidate:
    word: str
    distance: int
    frequency: float


@dataclass(frozen=True)
class SpellingDecision:
    replacement: str | None
    candidates: tuple[SpellingCandidate, ...]

    @property
    def applied(self) -> bool:
        return self.replacement is not None


class SpellingResolver:
    """Find close indexed headwords without overriding valid input.

    The resolver holds references to the daemon's existing sorted headword and
    frequency structures. Its only additional index groups alphabetic words by
    length so each request scans the exact length window implied by its edit
    distance cutoff.
    """

    def __init__(
        self,
        sorted_headwords: Sequence[str],
        alphabetic_words_by_length: Mapping[int, Sequence[str]],
        literary_frequency: Mapping[str, float],
    ) -> None:
        self._headwords = sorted_headwords
        self._words_by_length = alphabetic_words_by_length
        self._frequency = literary_frequency

    def _is_indexed(self, word: str) -> bool:
        position = bisect.bisect_left(self._headwords, word)
        return position < len(self._headwords) and self._headwords[position] == word

    def resolve(self, query: str) -> SpellingDecision | None:
        word = query.lower()
        if len(word) < MINIMUM_QUERY_LENGTH or not word.isalpha():
            return None
        if self._is_indexed(word):
            return None

        maximum_distance = (
            SHORT_MAX_DISTANCE if len(word) < LONG_QUERY_LENGTH else LONG_MAX_DISTANCE
        )
        matches: list[SpellingCandidate] = []
        for candidate_length in range(
            len(word) - maximum_distance,
            len(word) + maximum_distance + 1,
        ):
            choices = self._words_by_length.get(candidate_length)
            if not choices:
                continue
            extracted = process.extract(
                word,
                choices,
                scorer=DamerauLevenshtein.distance,
                score_cutoff=maximum_distance,
                score_hint=maximum_distance,
                limit=None,
            )
            matches.extend(
                SpellingCandidate(
                    candidate,
                    int(distance),
                    float(self._frequency.get(candidate, 0.0)),
                )
                for candidate, distance, _index in extracted
            )

        if not matches:
            return None

        matches.sort(key=lambda item: (item.distance, -item.frequency, item.word))
        closest_distance = matches[0].distance
        closest = [item for item in matches if item.distance == closest_distance]

        replacement = None
        if len(closest) == 1:
            replacement = closest[0].word
        elif (
            len(word) >= LONG_QUERY_LENGTH
            and closest[0].frequency - closest[1].frequency
            >= FREQUENCY_LEAD_THRESHOLD
        ):
            replacement = closest[0].word

        return SpellingDecision(replacement, tuple(matches[:MAX_SUGGESTIONS]))


def correction_payload(
    original: str,
    decision: SpellingDecision | None,
) -> dict | None:
    if decision is None:
        return None
    suggestions = [
        {"word": candidate.word, "distance": candidate.distance}
        for candidate in decision.candidates
    ]
    return {
        "applied": decision.applied,
        "original": original,
        "replacement": decision.replacement,
        "suggestions": suggestions,
    }
