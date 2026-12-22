"""Find headwords that sound like text spelled by ear ("rondayvoo")."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from revdict.compact_index import MISSING_U32, CompactFacets
from revdict.dictionary import CompactWordIndex
from revdict.models import phonetics


# A cheap uniform edit distance picks the pool; the sound-aware cost ranks it.
POOL_SIZE = 1500
POOL_MAX_DISTANCE = 0.67
MAX_DISTANCE = 0.45
FREQUENCY_WEIGHT = 0.04
WORDS_PER_PRONUNCIATION = 3

UNRELATED_COST = 1.0
SIMILAR_CONSONANT_COST = 0.4
SIMILAR_VOWEL_COST = 0.3
OTHER_VOWEL_COST = 0.6
WEAK_SOUND_GAP_COST = 0.6

SIMILAR_CONSONANTS = tuple(
    frozenset(group.split())
    for group in (
        "S Z SH ZH", "CH SH JH ZH", "T D", "P B", "K G", "F V", "M N NG", "TH DH T", "W V", "ER R",
    )
)
SIMILAR_VOWELS = tuple(
    frozenset(group.split())
    for group in ("AA AO AH OW", "IH IY EY", "EH AE IH", "UH UW OW", "AH IH EH UH", "ER AH EH UH")
)
EASILY_DROPPED_CONSONANTS = frozenset({"HH", "R", "Y"})


def _is_vowel(sound: str) -> bool:
    return sound[0] in "AEIOU"


def _substitution_cost(left: str, right: str) -> float:
    if left == right:
        return 0.0
    if _is_vowel(left) and _is_vowel(right):
        similar = any(left in group and right in group for group in SIMILAR_VOWELS)
        return SIMILAR_VOWEL_COST if similar else OTHER_VOWEL_COST
    if any(left in group and right in group for group in SIMILAR_CONSONANTS):
        return SIMILAR_CONSONANT_COST
    return UNRELATED_COST


def _gap_cost(sound: str) -> float:
    if _is_vowel(sound) or sound in EASILY_DROPPED_CONSONANTS:
        return WEAK_SOUND_GAP_COST
    return UNRELATED_COST


def _resolve_phonemes(text: str) -> list[str] | None:
    resolved = phonetics.resolve(text, "noun")
    return resolved["phonemes"] if resolved else None


class SoundMatcher:
    """Nearest stored pronunciations for one typed word, common words first."""

    def __init__(
        self,
        headwords: Sequence[str],
        sounds: Sequence[str],
        pronunciations: Sequence[bytes],
        word_ids: np.ndarray,
        word_starts: np.ndarray,
        frequencies: np.ndarray,
        to_phonemes: Callable[[str], Sequence[str] | None],
    ) -> None:
        self._headwords = headwords
        self._codes = {sound: code for code, sound in enumerate(sounds, start=1)}
        self._pronunciations = pronunciations
        # Words sharing pronunciation i are word_ids[word_starts[i]:word_starts[i + 1]],
        # most frequent first.
        self._word_ids = word_ids
        self._word_starts = word_starts
        self._frequencies = frequencies
        self._to_phonemes = to_phonemes
        self._substitutions = [[0.0] * (len(sounds) + 1)] + [
            [0.0] + [_substitution_cost(left, right) for right in sounds] for left in sounds
        ]
        self._gaps = [0.0] + [_gap_cost(sound) for sound in sounds]

    @classmethod
    def from_index(
        cls,
        word_index: CompactWordIndex,
        facets: CompactFacets,
        headwords: Sequence[str],
        to_phonemes: Callable[[str], Sequence[str] | None] = _resolve_phonemes,
    ) -> "SoundMatcher":
        row_sequences = np.asarray(facets.values["phonemes"])
        rows = np.flatnonzero(row_sequences != MISSING_U32)
        pairs = np.unique(
            np.column_stack((row_sequences[rows], np.asarray(word_index.row_headwords)[rows])),
            axis=0,
        )
        frequencies = np.nan_to_num(np.asarray(word_index.frequencies, dtype="float64"))
        order = np.lexsort((-frequencies[pairs[:, 1]], pairs[:, 0]))
        offsets = np.asarray(facets.phoneme_offsets).tolist()
        content = facets.phoneme_bytes.slice(0, len(facets.phoneme_bytes))
        return cls(
            headwords,
            list(facets.token_vocab),
            [content[start:end] for start, end in zip(offsets, offsets[1:])],
            pairs[order, 1],
            np.searchsorted(pairs[:, 0], np.arange(len(offsets))),
            frequencies,
            to_phonemes,
        )

    def _encode(self, text: str) -> bytes | None:
        if not text.isalpha():
            return None
        phonemes = self._to_phonemes(text)
        if not phonemes:
            return None
        try:
            return bytes(self._codes[phoneme.rstrip("012")] for phoneme in phonemes)
        except KeyError:
            return None

    def _distance(self, typed: bytes, stored: bytes) -> float:
        """Edit distance over sounds, normalized by the longer pronunciation."""
        gaps = self._gaps
        previous = [0.0]
        for sound in stored:
            previous.append(previous[-1] + gaps[sound])
        for sound in typed:
            substitutions, gap = self._substitutions[sound], gaps[sound]
            current = [previous[0] + gap]
            for column, other in enumerate(stored):
                current.append(
                    min(
                        previous[column] + substitutions[other],
                        previous[column + 1] + gap,
                        current[column] + gaps[other],
                    )
                )
            previous = current
        return previous[-1] / max(len(typed), len(stored))

    def match(self, text: str, limit: int = 20) -> list[str]:
        text = text.lower()
        typed = self._encode(text)
        if typed is None or limit <= 0:
            return []
        pool = process.extract(
            typed,
            self._pronunciations,
            scorer=Levenshtein.normalized_distance,
            score_cutoff=POOL_MAX_DISTANCE,
            limit=POOL_SIZE,
        )
        ranked = []
        for stored, _coarse, index in pool:
            distance = self._distance(typed, stored)
            if distance > MAX_DISTANCE:
                continue
            start, end = int(self._word_starts[index]), int(self._word_starts[index + 1])
            for word_id in self._word_ids[start:min(end, start + WORDS_PER_PRONUNCIATION + 1)].tolist():
                word = self._headwords[word_id]
                if word != text:
                    ranked.append((distance - FREQUENCY_WEIGHT * self._frequencies[word_id], word))
        ranked.sort()
        return list(dict.fromkeys(word for _score, word in ranked))[:limit]
