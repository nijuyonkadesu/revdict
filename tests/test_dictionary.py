import json
import gc
from pathlib import Path

from revdict import dictionary
from revdict.dictionary import (
    load_metadata,
    load_word_index,
    lookup_exact,
    write_compact_word_index,
)


def test_lookup_exact_returns_all_senses_case_insensitively():
    metadata = [
        {
            "headword": "bank",
            "pos": "noun",
            "definition": "a financial institution",
            "examples": [],
            "source": "wordnet",
        },
        {
            "headword": "bank",
            "pos": "noun",
            "definition": "the land alongside a river",
            "examples": [],
            "source": "wordnet",
        },
    ]
    word_index = {"bank": [0, 1]}

    result = lookup_exact("Bank", word_index, metadata)

    assert result["headword"] == "Bank"
    assert len(result["senses"]) == 2
    assert result["senses"][0]["definition"] == "a financial institution"


def test_lookup_exact_carries_raw_sentiwordnet_emolex_and_synonyms_fields_per_sense():
    """dictionary.py stays a raw lookup: it must surface the persisted
    sentiwordnet/emolex/synonyms fields per-sense so search.py can tag emotion
    and display synonyms without dictionary.py reaching into emotion.py itself."""
    metadata = [
        {
            "headword": "happy",
            "pos": "adjective",
            "definition": "feeling great pleasure",
            "examples": [],
            "source": "wordnet",
            "sentiwordnet": {"pos": 0.8, "neg": 0.0, "obj": 0.2},
            "emolex": ["joy", "positive"],
            "synonyms": ["glad", "content"],
        },
        {
            "headword": "happy",
            "pos": "adjective",
            "definition": "willing to do something",
            "examples": [],
            "source": "wiktionary",
        },
    ]
    word_index = {"happy": [0, 1]}

    result = lookup_exact("happy", word_index, metadata)

    first, second = result["senses"]
    assert first["sentiwordnet"] == {"pos": 0.8, "neg": 0.0, "obj": 0.2}
    assert first["emolex"] == ["joy", "positive"]
    assert first["synonyms"] == ["glad", "content"]
    # Wiktionary-sourced records lack these fields entirely -- must not KeyError.
    assert second["sentiwordnet"] is None
    assert second["emolex"] is None
    assert second["synonyms"] is None


def test_lookup_exact_returns_none_for_unknown_word():
    assert lookup_exact("zzznotarealword", {}, []) is None


def test_load_word_index_and_metadata_read_real_files(tmp_path):
    (tmp_path / "word_index.json").write_text(json.dumps({"bank": [0]}), encoding="utf-8")
    (tmp_path / "metadata.jsonl").write_text(
        json.dumps(
            {
                "headword": "bank",
                "pos": "noun",
                "definition": "a financial institution",
                "examples": [],
                "source": "wordnet",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    word_index = load_word_index(Path(tmp_path))
    metadata = load_metadata(Path(tmp_path))

    assert word_index == {"bank": [0]}
    assert metadata[0]["headword"] == "bank"


def test_load_metadata_decodes_only_requested_rows_and_caches_them(tmp_path, monkeypatch):
    records = [
        {
            "headword": "bank",
            "pos": "noun",
            "definition": "a financial institution",
        },
        {
            "headword": "brook",
            "pos": "noun",
            "definition": "a small stream",
        },
    ]
    (tmp_path / "metadata.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    real_loads = json.loads
    decoded = []

    def tracking_loads(value):
        decoded.append(value)
        return real_loads(value)

    monkeypatch.setattr(dictionary.json, "loads", tracking_loads)

    metadata = load_metadata(tmp_path)
    try:
        assert len(metadata) == 2
        assert decoded == []
        assert metadata[1] == records[1]
        assert len(decoded) == 1
        assert metadata[1] is metadata[1]
        assert len(decoded) == 1
        assert metadata[0] == records[0]
        assert len(decoded) == 2
    finally:
        metadata.close()


def test_load_word_index_prefers_compact_exact_mapping_without_decoding_json(
    tmp_path, monkeypatch
):
    expected = {"bank": [0, 2], "brook": [1], "zebra crossing": [3]}
    (tmp_path / "word_index.json").write_text(json.dumps(expected), encoding="utf-8")
    write_compact_word_index(tmp_path, expected)

    def fail_json_loads(_value):
        raise AssertionError("compact word index should not decode word_index.json")

    monkeypatch.setattr(dictionary.json, "loads", fail_json_loads)

    word_index = load_word_index(tmp_path)
    try:
        assert len(word_index) == len(expected)
        assert list(word_index) == sorted(expected)
        assert word_index.get("bank") == [0, 2]
        assert word_index["brook"] == [1]
        assert word_index.get("missing") is None
        assert dict(word_index.items()) == expected
    finally:
        word_index.close()


def test_compact_word_index_close_releases_every_mapped_artifact(tmp_path):
    expected = {"bank": [0, 1], "brook": [2]}
    (tmp_path / "word_index.json").write_text(json.dumps(expected), encoding="utf-8")
    write_compact_word_index(tmp_path, expected)
    artifacts = {
        (tmp_path / filename).resolve()
        for filename in dictionary.COMPACT_WORD_INDEX_ARTIFACTS
    }

    def open_artifact_descriptors() -> int:
        total = 0
        for descriptor in Path("/proc/self/fd").iterdir():
            try:
                if descriptor.resolve() in artifacts:
                    total += 1
            except OSError:
                continue
        return total

    gc.collect()
    baseline = open_artifact_descriptors()
    word_index = load_word_index(tmp_path)
    assert open_artifact_descriptors() > baseline

    word_index.close()

    assert open_artifact_descriptors() == baseline
