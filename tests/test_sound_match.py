import json

import pytest

from revdict.compact_index import CompactFacets, write_compact_artifacts
from revdict.dictionary import CompactWordIndex
from revdict.sound_match import SoundMatcher

# headword -> (pronunciation, frequency); None means the index has no pronunciation
WORDS = {
    "colonel": ("K ER N AH L", 4.0),
    "company": ("K AH M P AH N IY", 5.0),
    "faux pas": (None, 2.0),
    "kernel": ("K ER N AH L", 3.0),
    "lip": ("L IH P", 4.0),
    "obey": ("OW B EY", 3.5),
    "psychology": ("S AY K AA L AH JH IY", 4.0),
    "rendezvous": ("R AA N D IH V UW", 3.2),
    "sip": ("S IH P", 4.0),
    "zoo": ("Z UW", 4.0),
}
TYPED = {
    "kernal": "K ER N AH L",
    "kernel": "K ER N AH L",
    "rondayvoo": "R AA N D IY V EY OW",
    "sikology": "S IH K AA L AH JH IY",
    "vivid": "V IH V IH D",
    "zip": "Z IH P",
}


@pytest.fixture
def matcher(tmp_path):
    with (tmp_path / "metadata.jsonl").open("w", encoding="utf-8") as output:
        for word, (sounds, _frequency) in sorted(WORDS.items()):
            record = {
                "headword": word, "pos": "noun", "definition": word, "synonyms": [], "examples": [],
                "phonetics": sounds and {
                    "syllable_count": 1, "primary_vowel": "AH", "rhyme_key": "AH", "meter": "/",
                    "phonemes": sounds.split(),
                },
            }
            output.write(json.dumps(record) + "\n")
    write_compact_artifacts(
        tmp_path,
        {word: [row] for row, word in enumerate(sorted(WORDS))},
        {word: frequency for word, (_sounds, frequency) in WORDS.items()},
    )
    word_index, facets = CompactWordIndex(tmp_path), CompactFacets.open(tmp_path)
    try:
        yield SoundMatcher.from_index(
            word_index, facets, list(word_index),
            to_phonemes=lambda text: TYPED[text].split() if text in TYPED else None,
        )
    finally:
        facets.close()
        word_index.close()


@pytest.mark.parametrize(
    ("typed", "expected"), [("rondayvoo", "rendezvous"), ("sikology", "psychology")]
)
def test_spelling_by_ear_finds_the_intended_word_first(matcher, typed, expected):
    assert matcher.match(typed)[0] == expected


def test_typed_text_is_matched_regardless_of_case(matcher):
    assert matcher.match("Rondayvoo")[0] == "rendezvous"


def test_words_that_sound_identical_are_ordered_by_frequency(matcher):
    assert matcher.match("kernal")[:2] == ["colonel", "kernel"]


def test_a_known_word_offers_its_homophones_but_not_itself(matcher):
    matches = matcher.match("kernel")

    assert matches[0] == "colonel"
    assert "kernel" not in matches


def test_similar_sounds_rank_above_unrelated_sounds(matcher):
    """Z/S is a closer mishearing than Z/L, although both are one substitution."""
    assert matcher.match("zip") == ["sip", "lip"]


def test_nothing_is_offered_when_no_word_sounds_close(matcher):
    assert matcher.match("vivid") == []


@pytest.mark.parametrize("typed", ["", "bl*:snow", "faux pas", "unpronounceable"])
def test_text_without_a_pronunciation_has_no_matches(matcher, typed):
    assert matcher.match(typed) == []


def test_match_count_respects_the_limit(matcher):
    assert matcher.match("kernal", limit=1) == ["colonel"]
    assert matcher.match("kernal", limit=0) == []
