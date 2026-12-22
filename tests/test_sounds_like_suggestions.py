"""Ctrl-S swaps the query dropdown between spelling and sound suggestions."""
import json
import socket
import threading
import time
from contextlib import contextmanager

import pytest
from prompt_toolkit.application.current import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput

from revdict import daemon, tui

CTRL_S = b"\x13"


class FakeMatcher:
    def match(self, text, limit):
        return ["rendezvous", "randyvoo"][:limit] if text == "rondayvoo" else []


def _router(sound_matcher):
    words = ["pillage", "pillar", "pillow"]
    return daemon._UnixRequestRouter(
        lambda *_args, **_kwargs: pytest.fail("a suggestion request must not search"),
        threading.Lock(), words, {6: ["pillar", "pillow"], 7: ["pillage"]}, {}, [2.7, 3.7, 4.4],
        sound_matcher,
    )


def _ask(router, request):
    server, client = socket.socketpair()
    with client:
        client.settimeout(2)
        client.sendall(json.dumps(request).encode("utf-8"))
        client.shutdown(socket.SHUT_WR)
        router.serve(server)
        return json.loads(client.recv(65536).decode("utf-8"))


def test_daemon_serves_sound_matches_separately_from_autocomplete():
    router = _router(FakeMatcher())
    try:
        assert _ask(router, {"op": "sounds_like", "word": "rondayvoo", "limit": 1}) == {"suggestions": ["rendezvous"]}
        assert _ask(router, {"op": "autocomplete", "prefix": "pill", "limit": 3}) == {
            "suggestions": ["pillow", "pillar", "pillage"]
        }
    finally:
        router.close()


def test_daemon_without_pronunciations_returns_no_sound_matches():
    router = _router(None)
    try:
        assert _ask(router, {"op": "sounds_like", "word": "rondayvoo", "limit": 5}) == {"suggestions": []}
    finally:
        router.close()


def test_client_receives_sound_matches_over_the_daemon_socket(monkeypatch, tmp_path):
    path = tmp_path / "d.sock"
    monkeypatch.setattr(daemon, "DAEMON_SOCKET_PATH", path)
    assert daemon.send_sounds_like("rondayvoo") == []  # no daemon

    router = _router(FakeMatcher())
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(path))
        server.listen(1)
        thread = threading.Thread(target=lambda: router.serve(server.accept()[0]))
        thread.start()
        try:
            assert daemon.send_sounds_like("rondayvoo") == ["rendezvous", "randyvoo"]
        finally:
            thread.join(timeout=2)
            router.close()


def _eventually(condition):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def _dropdown(ui):
    state = ui.query.control.buffer.complete_state
    return [item.text for item in state.completions] if state is not None else []


def _query_line(ui):
    screen = ui.application.renderer.last_rendered_screen
    if screen is None:
        return ""
    return "".join(screen.data_buffer[1][column].char for column in range(ui.application.output.get_size().columns))


@contextmanager
def _running_ui(monkeypatch, *, spelling=None, sound=None, columns=80):
    monkeypatch.setattr(daemon, "send_autocomplete", spelling or (lambda _prefix, _limit: ["rondavel"]))
    monkeypatch.setattr(daemon, "send_sounds_like", sound or (lambda _word, _limit: ["rendezvous", "randyvoo"]))
    output = DummyOutput()
    output.get_size = lambda: Size(rows=40, columns=columns)
    with create_pipe_input() as keys, create_app_session(input=keys, output=output):
        ui = tui.NativeTui(lambda _query, **_kwargs: {"exact_match": None, "candidates": []})
        runner = threading.Thread(target=ui.run)
        runner.start()
        try:
            yield ui, keys
        finally:
            keys.send_bytes(b"\x03")
            runner.join(timeout=2)
            ui.close()


def test_ctrl_s_swaps_the_dropdown_and_back_without_changing_the_query(monkeypatch):
    with _running_ui(monkeypatch) as (ui, keys):
        keys.send_bytes(b"rondayvoo")
        assert _eventually(lambda: _dropdown(ui) == ["rondavel"])
        assert _eventually(lambda: "> rondayvoo" in _query_line(ui) and "[Ctrl-S] Sound Match" in _query_line(ui))

        keys.send_bytes(CTRL_S)
        assert _eventually(lambda: _dropdown(ui) == ["rendezvous", "randyvoo"])
        assert _eventually(lambda: "sound> rondayvoo" in _query_line(ui) and "[Ctrl-S] Spell Match" in _query_line(ui))

        keys.send_bytes(CTRL_S)
        assert _eventually(lambda: _dropdown(ui) == ["rondavel"])
        assert ui.query.text == "rondayvoo"


def test_clicking_the_button_swaps_the_dropdown(monkeypatch):
    with _running_ui(monkeypatch) as (ui, keys):
        keys.send_bytes(b"rondayvoo")
        assert _eventually(lambda: _dropdown(ui) == ["rondavel"] and "[Ctrl-S]" in _query_line(ui))
        column = _query_line(ui).index("[Ctrl-S]") + 3
        keys.send_bytes(f"\x1b[<0;{column};2M\x1b[<0;{column};2m".encode())  # press, release
        assert _eventually(lambda: _dropdown(ui) == ["rendezvous", "randyvoo"])
        assert ui.application.layout.has_focus(ui.query)


def test_ctrl_s_before_typing_keeps_sound_suggestions_while_typing(monkeypatch):
    with _running_ui(monkeypatch) as (ui, keys):
        keys.send_bytes(CTRL_S + b"rondayvoo")
        assert _eventually(lambda: ui.query.text == "rondayvoo" and _dropdown(ui) == ["rendezvous", "randyvoo"])


def test_ctrl_s_during_a_slow_lookup_still_shows_sound_suggestions(monkeypatch):
    """prompt-toolkit ignores a second completion request while one is running."""
    started, release = threading.Event(), threading.Event()

    def slow_spelling(_prefix, _limit):
        started.set()
        assert release.wait(timeout=2)
        return ["rondavel"]

    with _running_ui(monkeypatch, spelling=slow_spelling) as (ui, keys):
        try:
            keys.send_bytes(b"r")
            assert started.wait(timeout=2)
            keys.send_bytes(CTRL_S)
            assert _eventually(lambda: ui._sound_mode)
        finally:
            release.set()
        assert _eventually(lambda: _dropdown(ui) == ["rendezvous", "randyvoo"])


def test_picking_a_sound_suggestion_returns_to_spelling(monkeypatch):
    with _running_ui(monkeypatch) as (ui, keys):
        keys.send_bytes(CTRL_S + b"rondayvoo")
        assert _eventually(lambda: ui.query.text == "rondayvoo" and _dropdown(ui))
        keys.send_bytes(b"\r")
        assert _eventually(lambda: ui.query.text == "rendezvous")
        assert _eventually(lambda: "[Ctrl-S] Sound Match" in _query_line(ui))


def test_clearing_the_query_returns_to_spelling(monkeypatch):
    with _running_ui(monkeypatch) as (ui, keys):
        keys.send_bytes(CTRL_S + b"ro")
        assert _eventually(lambda: "sound> ro" in _query_line(ui))
        keys.send_bytes(b"\x7f\x7f")
        assert _eventually(lambda: ui.query.text == "" and "[Ctrl-S] Sound Match" in _query_line(ui))


def test_query_line_says_when_nothing_sounds_similar(monkeypatch):
    with _running_ui(monkeypatch, sound=lambda _word, _limit: []) as (ui, keys):
        keys.send_bytes(CTRL_S + b"xqz")
        assert _eventually(lambda: "no sound match" in _query_line(ui))
        keys.send_bytes(CTRL_S)
        assert _eventually(lambda: "no sound match" not in _query_line(ui))


def test_narrow_terminal_hides_the_button_but_keeps_the_shortcut(monkeypatch):
    with _running_ui(monkeypatch, columns=50) as (ui, keys):
        keys.send_bytes(b"rondayvoo" + CTRL_S)
        assert _eventually(lambda: _dropdown(ui) == ["rendezvous", "randyvoo"])
        assert _eventually(lambda: "sound> rondayvoo" in _query_line(ui))
        assert "Ctrl-S" not in _query_line(ui)


def test_help_lists_the_sound_shortcut():
    assert "**[Ctrl-S (query)]**" in tui.build_help_text()
