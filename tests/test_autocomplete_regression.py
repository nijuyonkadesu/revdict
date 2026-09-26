import json
import socket
import threading

import pytest

from revdict import daemon


def _words_by_length(words):
    result = {}
    for word in words:
        result.setdefault(len(word), []).append(word)
    return result


def test_aligned_autocomplete_preserves_frequency_rank_without_word_lookups():
    words = sorted(["pill", "pillage", "pillar", "pillow"])
    frequencies = {"pillage": 2.7, "pillar": 3.7, "pillow": 4.4}
    expected = daemon._autocomplete_suggest(
        "pill",
        3,
        words,
        _words_by_length(words),
        frequencies,
    )

    class NoStringLookups(dict):
        def get(self, *_args, **_kwargs):
            raise AssertionError("aligned autocomplete must not look frequency up by word")

    aligned = [float("nan"), 2.7, 3.7, 4.4]
    actual = daemon._autocomplete_suggest(
        "pill",
        3,
        words,
        _words_by_length(words),
        NoStringLookups(),
        aligned,
    )

    assert actual == expected == ["pillow", "pillar", "pillage"]


def test_aligned_autocomplete_rejects_misaligned_frequency_rows():
    words = ["pillage", "pillar", "pillow"]

    with pytest.raises(ValueError, match="not aligned"):
        daemon._autocomplete_suggest(
            "pill",
            2,
            words,
            _words_by_length(words),
            {},
            [4.4],
        )


def test_autocomplete_is_served_while_a_semantic_search_is_running():
    search_started = threading.Event()
    release_search = threading.Event()
    search_finished = threading.Event()

    def blocking_search(query, **_kwargs):
        assert query == "a feeling of joy"
        search_started.set()
        assert release_search.wait(timeout=2)
        search_finished.set()
        return {"exact_match": None, "candidates": []}

    words = ["pillage", "pillar", "pillow"]
    router = daemon._UnixRequestRouter(
        blocking_search,
        threading.Lock(),
        words,
        _words_by_length(words),
        {},
        [2.7, 3.7, 4.4],
    )
    search_server, search_client = socket.socketpair()
    autocomplete_server, autocomplete_client = socket.socketpair()
    search_client.settimeout(2)
    autocomplete_client.settimeout(1)
    try:
        search_client.sendall(
            json.dumps({"query": "a feeling of joy", "top_n": 10}).encode("utf-8")
        )
        search_client.shutdown(socket.SHUT_WR)
        router.serve(search_server)
        assert search_started.wait(timeout=1)

        autocomplete_client.sendall(
            json.dumps({"op": "autocomplete", "prefix": "pill", "limit": 2}).encode(
                "utf-8"
            )
        )
        autocomplete_client.shutdown(socket.SHUT_WR)
        router.serve(autocomplete_server)
        response = json.loads(autocomplete_client.recv(65536).decode("utf-8"))

        assert response == {"suggestions": ["pillow", "pillar"]}
        assert not search_finished.is_set()

        release_search.set()
        search_response = json.loads(search_client.recv(65536).decode("utf-8"))
        assert search_response == {"exact_match": None, "candidates": []}
    finally:
        release_search.set()
        search_client.close()
        autocomplete_client.close()
        router.close()
