"""The native, daemon-backed terminal interface for revdict."""

from __future__ import annotations

import asyncio
import hashlib
from io import StringIO
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.application.current import get_app
from prompt_toolkit.completion import Completer, Completion, ThreadedCompleter
from prompt_toolkit.filters import has_completions, has_focus
from prompt_toolkit.layout import Float, FloatContainer, HSplit, VSplit, Window
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.data_structures import Point
from prompt_toolkit.output.color_depth import ColorDepth
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import Button, Dialog, Label, RadioList
from rich.console import Console
from rich.markdown import Markdown

from revdict.category import CATEGORIES
from revdict import chat as chat_module
from revdict import daemon
from revdict import onelook
from revdict.picker import matched_sense_text
from revdict.phonetics import ARPABET_VOWELS, is_valid_meter_pattern
from revdict.progress import STAGES
from revdict.sort import SORT_MODES


LIVE_TUI_TOP_N = 50
COMPACT_PANE_MAX_COLUMNS = 99
RESULT_MARKER_WIDTH = 2
RESULT_HEADWORD_COL_WIDTH = 16
RESULT_POS_COL_WIDTH = 12
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


@dataclass(frozen=True)
class Osc8Link:
    url: str
    link_id: str


@dataclass(frozen=True)
class TerminalTheme:
    """Semantic styles expressed through the user's terminal ANSI palette."""

    no_color: bool
    truecolor: bool
    colorfgbg: str | None
    accent: str

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
        *,
        truecolor_requested: bool | None = None,
    ) -> TerminalTheme:
        environment = os.environ if environment is None else environment
        no_color = "NO_COLOR" in environment
        accent = environment.get("REVDICT_ACCENT", "green").casefold()
        if accent not in {"green", "yellow", "magenta"}:
            accent = "green"
        truecolor = (
            not no_color
            and truecolor_requested is not False
            and environment.get("COLORTERM", "").casefold() in {"truecolor", "24bit"}
        )
        return cls(no_color, truecolor, environment.get("COLORFGBG"), accent)

    @property
    def color_depth(self) -> ColorDepth:
        if self.no_color:
            return ColorDepth.DEPTH_1_BIT
        return ColorDepth.DEPTH_24_BIT if self.truecolor else ColorDepth.DEPTH_8_BIT

    @property
    def styles(self) -> dict[str, str]:
        if self.no_color:
            return {
                "query": "bold", "muted": "dim", "border": "bold", "section.title": "bold",
                "result.headword": "bold", "result.pos": "dim", "result.selected": "reverse dim",
                "result.sentiment.positive": "", "result.sentiment.negative": "", "result.confidence": "",
                "stress": "", "stress.nuclear": "reverse", "stress.prominent": "bold",
                "stress.secondary": "underline", "stress.reduced": "dim",
                "scrollbar.thumb": "", "scrollbar.track": "dim",
                "button.key": "bold", "button.label": "", "button.label.focused": "bold",
                "chat.user.label": "bold", "chat.assistant.label": "bold",
                "chat.user.bubble": "reverse", "chat.assistant.bubble": "",
                "chat.error": "bold", "dialog.body": "", "dialog": "",
            }
        return {
            "query": "bold", "muted": "dim", "border": "bold", "section.title": "bold",
            "result.headword": f"ansi{self.accent} bold", "result.pos": "dim", "result.selected": "reverse dim",
            "result.sentiment.positive": "ansigreen", "result.sentiment.negative": "ansired", "result.confidence": "ansimagenta",
            "stress": "fg:#ffcc00", "stress.nuclear": "reverse", "stress.prominent": "bold",
            "stress.secondary": "underline", "stress.reduced": "dim",
            "scrollbar.thumb": "", "scrollbar.track": "dim",
            "button.key": "bold", "button.label": "", "button.label.focused": "ansimagenta bold",
            "chat.user.label": f"ansi{self.accent} bold", "chat.assistant.label": "bold",
            "chat.user.bubble": f"bg:ansi{self.accent} ansiblack", "chat.assistant.bubble": "reverse",
            "chat.error": "ansired bold", "dialog.body": "reverse", "dialog": "",
        }


class ProportionalScrollbarMargin(ScrollbarMargin):
    """A compact, readable scrollbar with no arrow-button chrome."""

    def __init__(self) -> None:
        super().__init__(display_arrows=False)

    def create_margin(self, window_render_info, width: int, height: int):
        content_height = window_render_info.content_height
        track_height = min(height, window_render_info.window_height)
        if content_height <= 0 or track_height <= 0:
            return []
        visible = len(window_render_info.displayed_lines)
        thumb_height = min(track_height, max(1, round(track_height * visible / content_height)))
        scrollable = max(1, content_height - window_render_info.window_height)
        top = round((track_height - thumb_height) * window_render_info.vertical_scroll / scrollable)
        fragments = []
        for row in range(track_height):
            is_thumb = top <= row < top + thumb_height
            fragments.append(("class:scrollbar.thumb" if is_thumb else "class:scrollbar.track", "█" if is_thumb else "░"))
            if row + 1 < track_height:
                fragments.append(("", "\n"))
        return fragments


class HairlineSection:
    """A titled section with one rule, replacing heavyweight box chrome."""

    def __init__(self, body, title: str, *, width=None, height=None) -> None:
        self.title = title
        title_rule = VSplit(
            [
                Window(width=1, height=1, char="─", style="class:border"),
                Label(f" {title} ", style="class:section.title", dont_extend_width=True),
                Window(height=1, char="─", style="class:border"),
            ],
            height=1,
        )
        self.container = HSplit([title_rule, body], padding=0, width=width, height=height)

    def __pt_container__(self):
        return self.container


class FooterButton(Button):
    """A clickable keybinding whose structure remains legible without colour."""

    def __init__(self, key: str, label: str, handler: Callable[[], None]) -> None:
        self.key, self.label = key, label
        super().__init__(f"[{key}] {label}", handler=handler, width=get_cwidth(f"[{key}] {label}"), left_symbol="", right_symbol="")
        self.window.style = ""

    def _get_text_fragments(self):
        def handler(mouse_event: MouseEvent) -> None:
            if self.handler is not None and mouse_event.event_type == MouseEventType.MOUSE_UP:
                self.handler()

        try:
            focused = get_app().layout.has_focus(self)
        except AttributeError:
            focused = False
        label_style = "class:button.label.focused" if focused else "class:button.label"
        padding = " " * max(0, self.width - get_cwidth(self.text))
        return [
            ("class:button.key", f"[{self.key}]", handler),
            (label_style, f" {self.label}{padding}", handler),
        ]


class ValidationError(ValueError):
    """A control value cannot be submitted to the search backend."""


@dataclass(frozen=True)
class ControlSpec:
    label: str
    help_text: str
    kind: str = "text"
    choices: tuple[tuple[str | None, str], ...] = ()


SORT_CHOICES = tuple(
    zip(
        (None,) + SORT_MODES[1:],
        ("Relevance", "A–Z", "Z–A", "Shortest", "Longest", "Most common", "Least common", "Most formal", "Oldest", "Most modern", "Most lyrical"),
        strict=True,
    )
)
CATEGORY_CHOICES = (
    (None, "All words"), ("noun", "Nouns"), ("adjective", "Adjectives"),
    ("verb", "Verbs"), ("adverb", "Adverbs"), ("idiom_slang", "Idioms and slang"),
    ("old", "Historic and archaic"),
)


@dataclass
class SearchControls:
    """The TUI's single source of truth for each supported filter."""

    sort_mode: str | None = field(default=None, metadata={"spec": ControlSpec("Sort", "How candidates are ordered.", "radio", SORT_CHOICES)})
    category: str | None = field(default=None, metadata={"spec": ControlSpec("Category", "Limit candidates by part of speech or register.", "radio", CATEGORY_CHOICES)})
    syllables: int | None = field(default=None, metadata={"spec": ControlSpec("Syllables", "Whole number, zero or greater.")})
    primary_vowel: str | None = field(default=None, metadata={"spec": ControlSpec("Primary vowel", "ARPAbet vowel: " + ", ".join(sorted(ARPABET_VOWELS)))})
    rhymes_with: str | None = field(default=None, metadata={"spec": ControlSpec("Rhymes with", "A word whose final rhyme should match.")})
    sounds_like: str | None = field(default=None, metadata={"spec": ControlSpec("Sounds like", "A word whose pronunciation should match.")})
    meter: str | None = field(default=None, metadata={"spec": ControlSpec("Meter", "Use / for stressed and x for unstressed syllables.")})

    def validate(self) -> None:
        if self.sort_mode is not None and self.sort_mode not in SORT_MODES:
            raise ValidationError("Unknown sort mode.")
        if self.category is not None and self.category not in CATEGORIES:
            raise ValidationError("Unknown category.")
        if self.syllables is not None and self.syllables < 0:
            raise ValidationError("Syllables must be zero or greater.")
        if self.primary_vowel is not None and self.primary_vowel not in ARPABET_VOWELS:
            raise ValidationError("Primary vowel must be an ARPAbet vowel.")
        if self.meter is not None and not is_valid_meter_pattern(
            self.meter,
            allow_empty=True,
        ):
            raise ValidationError("Meter may contain only / and x.")
        if self.rhymes_with is not None and not self.rhymes_with.strip():
            raise ValidationError("Rhymes-with target cannot be blank.")
        if self.sounds_like is not None and not self.sounds_like.strip():
            raise ValidationError("Sounds-like target cannot be blank.")

    def as_search_kwargs(self) -> dict[str, Any]:
        self.validate()
        return {item.name: getattr(self, item.name) for item in fields(self)}


@dataclass(frozen=True)
class UiAction:
    key: str
    description: str
    button_label: str | None = None


@dataclass(frozen=True)
class ChatSessionKey:
    """An exact dictionary sense, independent of the selected chat provider."""

    headword: str
    part_of_speech: str
    definition: str

    @classmethod
    def from_context(cls, context: chat_module.LexicalContext) -> ChatSessionKey:
        return cls(context.headword, context.part_of_speech, context.definition)


GLOBAL_CHAT_KEY = ChatSessionKey("", "", "")


@dataclass
class ChatTurn:
    role: str
    text: str
    request_text: str | None = None
    pending: bool = False
    error: str | None = None


@dataclass
class ChatSession:
    bootstrap: str
    history: list[tuple[str, str]]
    turns: list[ChatTurn] = field(default_factory=list)
    streamed_answer: str = ""
    draft: str = ""
    draft_sense: ChatSessionKey | None = None


class ChatSessionRequestError(RuntimeError):
    """Associates an asynchronous provider failure with its initiating session."""

    def __init__(
        self,
        key: ChatSessionKey,
        provider: chat_module.ProviderSettings,
        error: Exception,
    ) -> None:
        self.key = key
        self.provider = provider
        self.original_error = error
        super().__init__(str(error))


# Below this width the query needs the room; Ctrl-S itself still works.
SOUND_BUTTON_MIN_COLUMNS = 60

ACTIONS = (
    UiAction("F1", "Toggle generated help", "Help"), UiAction("F2", "Open or close filters", "Filters"),
    UiAction("F3", "Toggle preview", "Preview"), UiAction("F4", "Toggle writing chat", "Chat"),
    UiAction("F5", "Open or save chat provider settings", "Setup"),
    UiAction("Enter (chat)", "Send chat message"), UiAction("Ctrl-J (chat)", "Insert a newline"),
    UiAction("Ctrl-S (query)", "Switch suggestions between spelling and sound"),
    UiAction("Ctrl-R", "Cycle sort order"),
    UiAction("Ctrl-Z (chat)", "Undo the latest chat turn"),
    UiAction("Ctrl-Y (chat)", "Retry the latest chat response"),
    UiAction("Ctrl-N / Ctrl-P", "Select next / previous result"), UiAction("Enter (query)", "Copy selected headword"),
    UiAction("Ctrl-O (query)", "Copy and open selected OneLook link"),
    UiAction("Esc", "Clear query, then quit"), UiAction("Ctrl-C", "Quit"),
)
QUERY_HELP = (
    ("blue* / *bird / bl????rd", "prefix, suffix, and wildcard patterns"),
    ("//letters", "anagram"), ("-abcd / +abcd", "exclude letters / allowed letters"),
    ("pattern:meaning / :meaning", "combined or explicit meaning search"),
    ("**word** / expand:nasa", "phrase contains / initials expansion"),
)


def build_help_text() -> str:
    """Build rich, data-driven Help Markdown from the UI's actual controls."""
    lines = [
        "Search by meaning, spelling, sound, or rhythm. Every control below is live in this interface.",
        "",
        "## Query syntax",
    ]
    lines.extend(f"- **`{query}`** — {description}" for query, description in QUERY_HELP)
    lines.extend(["", "## Filters"])
    for item in fields(SearchControls):
        spec: ControlSpec = item.metadata["spec"]
        choices = f" _Choices: {', '.join(label for _, label in spec.choices)}._" if spec.choices else ""
        lines.append(f"- **{spec.label}** — {spec.help_text}{choices}")
    lines.extend(["", "## Keyboard"])
    lines.extend(f"- **[{action.key}]** — {action.description}" for action in ACTIONS)
    return "\n".join(lines)


def _strip_ansi(value: str) -> str:
    return _ANSI_ESCAPE.sub("", value)


def format_candidate_preview(candidate: dict) -> str:
    """Return a plain-text version for tests, copy paths, and non-ANSI fallbacks."""
    lines = [f"{candidate['headword']} ({candidate['pos']})", "", candidate["definition"]]
    matched = matched_sense_text(candidate)
    if matched:
        lines.extend(["", matched])
    synonyms = candidate.get("synonyms") or []
    if synonyms:
        lines.extend(["", "Synonyms: " + ", ".join(synonyms)])
    emotion_display = candidate.get("emotion_display", candidate["label"])
    lines.extend([f"Emotion: {emotion_display} · {candidate['polarity']}", f"Match confidence: {candidate['relevance']}%"])
    if candidate.get("stress"):
        lines.append("Stress: " + _strip_ansi(candidate["stress"]).rstrip())
    examples = candidate.get("examples") or []
    if examples:
        lines.extend(["", 'Example: "' + examples[0] + '"'])
    return "\n".join(lines)


def _stress_fragments(value: str, *, no_color: bool) -> list[tuple[str, str]]:
    """Map every stress span to a dotted class rooted at ``stress``.

    FormattedText fragments are independent. ``class:stress.nuclear`` lets
    prompt_toolkit expand both the pinned gold base and the reverse-video
    modifier for the same fragment; combining ``class:stress`` with a bare
    ``reverse`` token does not reliably retain that inheritance.
    """
    fragments: list[tuple[str, str]] = []

    def append(style: str, text: str) -> None:
        if not text:
            return
        if fragments and fragments[-1][0] == style:
            previous_style, previous_text = fragments[-1]
            fragments[-1] = (previous_style, previous_text + text)
        else:
            fragments.append((style, text))

    for style, text, *_ in to_formatted_text(ANSI(value.rstrip())):
        attributes = tuple(attribute for attribute in ("bold", "italic", "underline", "reverse", "dim") if attribute in style)
        is_stress_marker = "ansiyellow" in style or "#d7d700" in style
        if is_stress_marker:
            prominence = next(
                (
                    name
                    for attribute, name in (
                        ("reverse", "nuclear"),
                        ("underline", "secondary"),
                        ("dim", "reduced"),
                        ("bold", "prominent"),
                    )
                    if attribute in attributes
                ),
                None,
            )
            mapped_style = f"class:stress.{prominence}" if prominence else "class:stress"
        elif "#" in style or "ansi" in style:
            mapped_style = " ".join(("class:muted", *attributes))
        else:
            mapped_style = " ".join(attributes)
        append(mapped_style, text)
    return fragments


def candidate_preview_fragments(candidate: dict, *, no_color: bool | None = None):
    """Render semantic preview fields without painting over the terminal theme."""
    no_color = "NO_COLOR" in os.environ if no_color is None else no_color
    fragments = [
        ("class:result.headword", candidate["headword"]),
        ("class:result.pos", f" ({candidate['pos']})"),
        ("", f"\n\n{candidate['definition']}"),
    ]
    matched = matched_sense_text(candidate)
    if matched:
        fragments.append(("", "\n\n" + matched))
    synonyms = candidate.get("synonyms") or []
    if synonyms:
        fragments.append(("", "\n\nSynonyms: " + ", ".join(synonyms)))
    polarity = candidate.get("polarity", "neutral")
    sentiment_style = f"class:result.sentiment.{polarity}" if polarity in {"positive", "negative"} else ""
    fragments.extend([
        ("", "\nEmotion: "),
        (sentiment_style, f"{candidate.get('emotion_display', candidate['label'])} · {polarity}"),
        ("", "\nMatch confidence: "),
        ("class:result.confidence", f"{candidate['relevance']}%"),
    ])
    if candidate.get("stress"):
        fragments.extend([("", "\nStress: "), *_stress_fragments(candidate["stress"], no_color=no_color)])
    examples = candidate.get("examples") or []
    if examples:
        fragments.append(("", '\n\nExample: "' + examples[0] + '"'))
    return fragments


def osc8_link_fragments(url: str, label: str | None = None):
    """Mark text for redraw-safe OSC 8 expansion during line wrapping."""
    label = url if label is None else label
    link_id = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    link_style = f"class:osc8.link.{link_id} underline"
    return [(link_style, label, Osc8Link(url, link_id))]


def onelook_link_fragments(headword: str):
    """Render an OSC 8 link for the selected OneLook result."""
    url = onelook.build_result_url(headword)

    return [
        ("class:muted", "\n\nOneLook: "),
        *osc8_link_fragments(url),
    ]


def markdown_fragments(markdown: str, width: int = 120):
    """Render Markdown through Rich, retaining terminal attributes but no colours."""
    console = Console(
        file=StringIO(),
        force_terminal=True,
        color_system=None,
        width=max(1, width),
    )
    fragments: list[tuple[str, str]] = []

    def append(style: str, text: str) -> None:
        if not text:
            return
        if fragments and fragments[-1][0] == style:
            fragments[-1] = (style, fragments[-1][1] + text)
        else:
            fragments.append((style, text))

    def trim_line_padding() -> None:
        while fragments and fragments[-1][1].endswith(" "):
            style, text = fragments[-1]
            text = text.rstrip(" ")
            if text:
                fragments[-1] = (style, text)
                return
            fragments.pop()

    for segment in console.render(Markdown(markdown)):
        style = segment.style
        attributes = [
            name
            for name in ("bold", "italic", "underline", "reverse", "dim", "strike")
            if style is not None and getattr(style, name, False)
        ]
        style = " ".join(attributes)
        for part in segment.text.splitlines(keepends=True):
            if part.endswith("\n"):
                append(style, part[:-1])
                trim_line_padding()
                append("", "\n")
            else:
                append(style, part)
    while fragments and fragments[-1][1].endswith("\n"):
        style, text = fragments[-1]
        text = text.rstrip("\n")
        if text:
            fragments[-1] = (style, text)
            break
        fragments.pop()
    trim_line_padding()
    return fragments


def word_wrap_fragments(fragments, width: int):
    """Wrap formatted text while retaining styles and mouse handlers."""
    width = max(1, width)
    lines: list[list[tuple]] = []
    line: list[tuple] = []
    word: list[tuple] = []
    used = 0
    word_width = 0
    pending_space = False

    def append_fragment(target, style: str, text: str, extra: tuple = ()) -> None:
        if target and target[-1][0] == style and target[-1][2:] == extra:
            target[-1] = (style, target[-1][1] + text, *extra)
        else:
            target.append((style, text, *extra))

    def osc8_link_in_word() -> Osc8Link | None:
        return next(
            (
                extra[0]
                for _style, _text, *extra in word
                if extra and isinstance(extra[0], Osc8Link)
            ),
            None,
        )

    def append_osc8_segment(
        target: list[tuple],
        segment: list[tuple[str, str]],
        link: Osc8Link,
    ) -> None:
        target.append(
            ("[ZeroWidthEscape]", f"\x1b]8;;{link.url}\x1b\\")
        )
        target.extend(segment)
        target.append(("[ZeroWidthEscape]", "\x1b]8;;\x1b\\"))
        # The ordinary blank cell gives prompt_toolkit a position at which to
        # emit the zero-width closer. Unlike a Unicode zero-width sentinel, it
        # cannot leave a glyph behind during differential redraws.
        target.append((f"class:osc8.sentinel.{link.link_id}", " "))

    def flush_osc8_word(link: Osc8Link) -> None:
        nonlocal line, word, used, word_width, pending_space
        separator = 1 if pending_space and line else 0
        required = separator + word_width + 1
        if line and used + required > width:
            lines.append(line)
            line = []
            used = 0
            separator = 0
        if separator:
            append_fragment(line, "", " ")
            used += 1

        visible = [(style, text) for style, text, *_extra in word]
        if word_width + 1 <= width:
            append_osc8_segment(line, visible, link)
            used += word_width + 1
        else:
            maximum_text_width = max(1, width - 1)
            segment: list[tuple[str, str]] = []
            segment_width = 0
            for style, text in visible:
                for character in text:
                    character_width = get_cwidth(character)
                    if segment and segment_width + character_width > maximum_text_width:
                        wrapped: list[tuple] = []
                        append_osc8_segment(wrapped, segment, link)
                        lines.append(wrapped)
                        segment = []
                        segment_width = 0
                    append_fragment(segment, style, character)
                    segment_width += character_width
            if segment:
                wrapped = []
                append_osc8_segment(wrapped, segment, link)
                lines.append(wrapped)
            line = []
            used = 0

        word = []
        word_width = 0
        pending_space = False

    def flush_word() -> None:
        nonlocal line, word, used, word_width, pending_space
        if not word:
            return
        osc8_link = osc8_link_in_word()
        if osc8_link is not None:
            flush_osc8_word(osc8_link)
            return
        if word_width > width and any(
            len(fragment) >= 3 or "[ZeroWidthEscape]" in fragment[0]
            for fragment in word
        ):
            if line:
                lines.append(line)
                line = []
                used = 0
            for style, text, *extra in word:
                if "[ZeroWidthEscape]" in style:
                    append_fragment(line, style, text, tuple(extra))
                    continue
                for character in text:
                    character_width = get_cwidth(character)
                    if line and used + character_width > width:
                        lines.append(line)
                        line = []
                        used = 0
                    append_fragment(line, style, character, tuple(extra))
                    used += character_width
            word = []
            word_width = 0
            pending_space = False
            return
        separator = 1 if pending_space and line else 0
        if line and used + separator + word_width > width:
            lines.append(line)
            line = []
            used = 0
            separator = 0
        if separator:
            append_fragment(line, "", " ")
            used += 1
        line.extend(word)
        used += word_width
        word = []
        word_width = 0
        pending_space = False

    for style, text, *extra in fragments:
        if extra and isinstance(extra[0], Osc8Link):
            flush_word()
            for character in text:
                append_fragment(word, style, character, tuple(extra))
                word_width += get_cwidth(character)
            flush_word()
            continue
        if "[ZeroWidthEscape]" in style:
            append_fragment(word, style, text, tuple(extra))
            continue
        for character in text:
            if character == "\n":
                flush_word()
                lines.append(line)
                line = []
                used = 0
                pending_space = False
            elif character.isspace():
                flush_word()
                pending_space = bool(line)
            else:
                append_fragment(word, style, character, tuple(extra))
                word_width += get_cwidth(character)
    flush_word()
    if line or not lines:
        lines.append(line)
    return lines


def chat_transcript_lines(turns: list[ChatTurn], width: int) -> list[list[tuple]]:
    """Render compact left/right chat bubbles without losing Markdown styling."""
    width = max(12, width)
    maximum_content_width = max(8, min(72, int(width * 0.68)) - 2)
    rendered: list[list[tuple]] = []

    for turn in turns:
        is_user = turn.role == "user"
        label = "You" if is_user else "Assistant"
        bubble_style = "class:chat.user.bubble" if is_user else "class:chat.assistant.bubble"
        label_style = "class:chat.user.label" if is_user else "class:chat.assistant.label"
        content = turn.text or ("Thinking…" if turn.pending else "No response received.")
        content_fragments = markdown_fragments(content, maximum_content_width)
        content_lines = word_wrap_fragments(content_fragments, maximum_content_width)
        content_width = max(
            1,
            *(sum(get_cwidth(fragment[1]) for fragment in line) for line in content_lines),
        )
        bubble_width = min(maximum_content_width, content_width)
        indent = max(0, width - bubble_width - 2) if is_user else 0
        label_indent = max(0, width - get_cwidth(label)) if is_user else 0
        rendered.append([("", " " * label_indent), (label_style, label)])
        for line in content_lines:
            used = sum(get_cwidth(fragment[1]) for fragment in line)
            bubble_line: list[tuple] = [("", " " * indent), (bubble_style, " ")]
            bubble_line.extend(
                (f"{bubble_style} {style}".strip(), text, *extra)
                for style, text, *extra in line
            )
            bubble_line.append((bubble_style, " " * (bubble_width - used + 1)))
            rendered.append(bubble_line)
        if turn.error:
            rendered.append([("class:chat.error", f"Request failed: {turn.error}")])
        rendered.append([])

    return rendered or [[("class:muted", "Start a conversation about the selected word.")]]


def format_progress_line(states: dict[str, str], details: dict[str, str]) -> str:
    """Summarize real daemon events without a timer-driven redraw loop."""
    finished = sum(states.get(stage.id) in {"completed", "skipped"} for stage in STAGES)
    active = next((stage for stage in STAGES if states.get(stage.id) == "active"), None)
    current = active or STAGES[min(finished, len(STAGES) - 1)]
    detail = details.get(current.id)
    line = f"Searching {finished * 100 // len(STAGES)}% · {STAGES.index(current) + 1}/{len(STAGES)} · {current.label}"
    return f"{line} — {detail}" if detail else line


def _truncate_to_width(text: str, width: int) -> str:
    if get_cwidth(text) <= width:
        return text
    if width <= 1:
        return "…"[:width]
    kept: list[str] = []
    used = 0
    for character in text:
        character_width = get_cwidth(character)
        if used + character_width > width - 1:
            break
        kept.append(character)
        used += character_width
    return "".join(kept) + "…"


def _pad_to_width(text: str, width: int) -> str:
    return text + " " * max(0, width - get_cwidth(text))


def _result_column_widths(rows: list[dict], width: int) -> tuple[int, int]:
    """Return stable columns while preserving definition room in narrow panes."""
    available = max(1, width - RESULT_MARKER_WIDTH)
    longest_definition_word = max((get_cwidth(word) for row in rows for word in row["definition"].split()), default=1)
    maximum_prefix = max(RESULT_MARKER_WIDTH + 8, width - longest_definition_word) - RESULT_MARKER_WIDTH
    if available >= RESULT_HEADWORD_COL_WIDTH + RESULT_POS_COL_WIDTH + 12 and maximum_prefix >= RESULT_HEADWORD_COL_WIDTH + RESULT_POS_COL_WIDTH:
        return RESULT_HEADWORD_COL_WIDTH, RESULT_POS_COL_WIDTH
    pos_width = min(RESULT_POS_COL_WIDTH, max(4, min(available // 3, maximum_prefix - 4)))
    headword_width = min(RESULT_HEADWORD_COL_WIDTH, max(4, maximum_prefix - pos_width))
    return headword_width, pos_width


def _wrap_result_fragments(rows: list[dict], selected_index: int, width: int):
    """Render aligned result columns with word-safe hanging definition indents."""
    all_lines: list[list[tuple[str, str]]] = []
    line_rows: list[int] = []
    width = max(1, width)
    headword_width, pos_width = _result_column_widths(rows, width)
    definition_column = min(width, RESULT_MARKER_WIDTH + headword_width + pos_width)

    for index, row in enumerate(rows):
        selected = index == selected_index
        selected_style = "class:result.selected" if selected else ""
        headword = _pad_to_width(_truncate_to_width(row["headword"], headword_width), headword_width)
        pos = _pad_to_width(_truncate_to_width(f"({row['pos']})", pos_width), pos_width)
        line = [
            ("", "❯ " if selected else "  "),
            ("class:result.headword", headword),
            ("class:result.pos", pos),
        ]
        used = definition_column

        def append_line() -> None:
            rendered_line = line or [("", "")]
            if selected:
                rendered_line = [
                    (f"{selected_style} {style}".strip(), text)
                    for style, text in rendered_line
                ]
                if used < width:
                    rendered_line.append((selected_style, " " * (width - used)))
            all_lines.append(rendered_line)
            line_rows.append(index)

        for word in row["definition"].split():
            separator = "" if used == definition_column else " "
            token = separator + word
            if used > definition_column and used + get_cwidth(token) > width:
                append_line()
                line = [("", " " * definition_column)]
                used = definition_column
                token = word
            line.append(("", token))
            used += get_cwidth(token)
        append_line()
    return all_lines or [[("", "Type a meaning or word to search.")]], line_rows or [-1]


class ResultsControl(UIControl):
    def __init__(
        self,
        rows: Callable[[], list[dict]],
        selected: Callable[[], int],
        on_move: Callable[[int], None],
        on_select: Callable[[int], None],
    ) -> None:
        self._rows, self._selected = rows, selected
        self._on_move, self._on_select = on_move, on_select
        self._line_rows: list[int] = []

    def create_content(self, width: int, height: int | None) -> UIContent:
        lines, line_rows = _wrap_result_fragments(self._rows(), self._selected(), width)
        self._line_rows = line_rows
        selected_line = next((line for line, row in enumerate(line_rows) if row == self._selected()), 0)
        return UIContent(
            get_line=lambda i: lines[i],
            line_count=len(lines),
            cursor_position=Point(x=0, y=selected_line),
            show_cursor=False,
        )

    def mouse_handler(self, mouse_event: MouseEvent):
        if mouse_event.event_type == MouseEventType.SCROLL_DOWN:
            self._on_move(1)
            return None
        if mouse_event.event_type == MouseEventType.SCROLL_UP:
            self._on_move(-1)
            return None
        if mouse_event.event_type == MouseEventType.MOUSE_DOWN and mouse_event.button == MouseButton.LEFT:
            if mouse_event.position.y < len(self._line_rows) and self._line_rows[mouse_event.position.y] >= 0:
                self._on_select(self._line_rows[mouse_event.position.y])
                return None
        return NotImplemented


class WordWrappedControl(UIControl):
    """A scrollable formatted-text control that never breaks words mid-token."""

    def __init__(self) -> None:
        self.fragments = []
        self._wrapped_lines = []
        self._cursor_line = 0

    def reset_scroll(self) -> None:
        self._cursor_line = 0

    def set_cursor_line(self, line: int) -> None:
        self._cursor_line = max(0, line)

    def create_content(self, width: int, height: int | None) -> UIContent:
        self._wrapped_lines = word_wrap_fragments(self.fragments, width)
        self._cursor_line = min(self._cursor_line, len(self._wrapped_lines) - 1)
        return UIContent(
            get_line=lambda i: self._wrapped_lines[i],
            line_count=len(self._wrapped_lines),
            cursor_position=Point(x=0, y=self._cursor_line),
            show_cursor=False,
        )

    def mouse_handler(self, mouse_event: MouseEvent):
        if not 0 <= mouse_event.position.y < len(self._wrapped_lines):
            return NotImplemented
        used = 0
        for fragment in self._wrapped_lines[mouse_event.position.y]:
            used += get_cwidth(fragment[1])
            if used > mouse_event.position.x:
                if len(fragment) >= 3:
                    return fragment[2](mouse_event)
                break
        return NotImplemented


class ChatTranscriptControl(UIControl):
    """A scrollable view of structured chat turns rendered as aligned bubbles."""

    def __init__(self, turns: Callable[[], list[ChatTurn]]) -> None:
        self._turns = turns
        self._lines: list[list[tuple]] = []
        self._cursor_line = 0
        self.follow = True

    def reset_scroll(self) -> None:
        self._cursor_line = 0

    def set_cursor_line(self, line: int) -> None:
        self._cursor_line = max(0, line)

    def create_content(self, width: int, height: int | None) -> UIContent:
        self._lines = chat_transcript_lines(self._turns(), width)
        self._cursor_line = min(self._cursor_line, len(self._lines) - 1)
        return UIContent(
            get_line=lambda i: self._lines[i],
            line_count=len(self._lines),
            cursor_position=Point(x=0, y=self._cursor_line),
            show_cursor=False,
        )

    def mouse_handler(self, mouse_event: MouseEvent):
        return NotImplemented


class MarkdownControl(WordWrappedControl):
    """A Rich Markdown document adapted to prompt-toolkit's scrollable text API."""

    def __init__(self) -> None:
        super().__init__()
        self.markdown = ""

    def create_content(self, width: int, height: int | None) -> UIContent:
        self.fragments = markdown_fragments(self.markdown, width)
        return super().create_content(width, height)


class MouseScrollableWindow(Window):
    """A Window whose wheel handler persists a viewport change and repaints."""

    def _mouse_handler(self, mouse_event: MouseEvent):
        if mouse_event.event_type not in {MouseEventType.SCROLL_DOWN, MouseEventType.SCROLL_UP}:
            return super()._mouse_handler(mouse_event)
        info = self.render_info
        if info is None:
            return NotImplemented
        step = 1 if mouse_event.event_type == MouseEventType.SCROLL_DOWN else -1
        maximum = max(0, info.content_height - info.window_height)
        self.vertical_scroll = max(0, min(maximum, self.vertical_scroll + step))
        set_cursor_line = getattr(self.content, "set_cursor_line", None)
        if set_cursor_line is not None:
            set_cursor_line(self.vertical_scroll)
        if hasattr(self.content, "follow"):
            self.content.follow = self.vertical_scroll >= maximum
        get_app().invalidate()
        return None


class TrackingRadioList(RadioList):
    def __init__(self, *args, on_change: Callable[[], None], **kwargs) -> None:
        self._on_change = on_change
        super().__init__(*args, **kwargs)

    def _handle_enter(self) -> None:
        before = self.current_value
        super()._handle_enter()
        if self.current_value != before:
            self._on_change()


class DebouncedSearchController:
    """One long-lived worker coalesces input without subprocess or thread churn."""

    def __init__(self, execute: Callable[..., dict], on_result: Callable[[dict], None], on_error: Callable[[Exception], None], *, on_progress: Callable[[dict], None] | None = None, debounce_seconds: float = 0.2, callback_scheduler: Callable[[Callable[[], None]], None] | None = None) -> None:
        self._execute, self._on_result, self._on_error, self._on_progress = execute, on_result, on_error, on_progress
        self._debounce_seconds = debounce_seconds
        self._schedule_callback = callback_scheduler or (lambda callback: callback())
        self._condition = threading.Condition()
        self._pending: tuple[int, str, SearchControls, float] | None = None
        self._generation = 0
        self._closed = False
        self._worker = threading.Thread(target=self._work, name="revdict-search", daemon=True)
        self._worker.start()

    def request(self, query: str, controls: SearchControls) -> None:
        with self._condition:
            if self._closed:
                return
            self._generation += 1
            self._pending = (self._generation, query, controls, time.monotonic() + self._debounce_seconds)
            self._condition.notify()

    def clear(self) -> None:
        with self._condition:
            if not self._closed:
                self._generation += 1
                self._pending = None
                self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()
        self._worker.join(timeout=0.2)

    def _work(self) -> None:
        while True:
            with self._condition:
                while not self._closed and self._pending is None:
                    self._condition.wait()
                if self._closed:
                    return
                generation, query, controls, due = self._pending
                delay = due - time.monotonic()
                if delay > 0:
                    self._condition.wait(delay)
                    continue
                self._pending = None
            try:
                result = self._execute(query, on_progress=lambda event, generation=generation: self._publish_progress(generation, event), **controls.as_search_kwargs())
            except Exception as error:
                self._schedule_callback(lambda generation=generation, error=error: self._publish_error(generation, error))
            else:
                self._schedule_callback(lambda generation=generation, result=result: self._publish_result(generation, result))

    def _current(self, generation: int) -> bool:
        with self._condition:
            return not self._closed and generation == self._generation

    def _publish_result(self, generation: int, result: dict) -> None:
        if self._current(generation):
            self._on_result(result)

    def _publish_error(self, generation: int, error: Exception) -> None:
        if self._current(generation):
            self._on_error(error)

    def _publish_progress(self, generation: int, event: dict) -> None:
        if self._on_progress is not None:
            self._schedule_callback(lambda generation=generation, event=event: self._current(generation) and self._on_progress(event))


class DaemonCompleter(Completer):
    """prompt_toolkit completer that fetches headword suggestions from the daemon.

    Suggestions are suppressed when the typed text is already an exact match
    for a dictionary headword — if the only match is the word itself, the
    dropdown stays hidden so it does not obscure an already-completed entry.
    """

    def __init__(self, send_fn: Callable[[str, int], list[str]]) -> None:
        self._send = send_fn

    def get_completions(self, document, complete_event):
        text_before_cursor = document.text_before_cursor
        if not text_before_cursor or text_before_cursor[-1].isspace():
            return
        prefix = text_before_cursor.rsplit(maxsplit=1)[-1]
        if not prefix:
            return
        for word in self._send(prefix, 20):
            yield Completion(word, start_position=-len(prefix))


class NativeTui:
    """A colour-neutral prompt-toolkit interface over the daemon-backed API."""

    def __init__(self, search_executor: Callable[..., dict], *, truecolor: bool | None = None, chat_per_word: bool = False) -> None:
        from prompt_toolkit.application import Application
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import ConditionalContainer, DynamicContainer, Layout
        from prompt_toolkit.layout.dimension import Dimension
        from prompt_toolkit.styles import Style
        from prompt_toolkit.widgets import TextArea

        self.theme = TerminalTheme.from_environment(truecolor_requested=truecolor)
        self._search_executor, self._show_controls, self._show_help, self._show_preview = search_executor, False, False, True
        self._chat_per_word = chat_per_word
        self._show_chat = False
        self._show_chat_settings = False
        self._chat_visible_before_settings = False
        self._rows: list[dict] = []
        self._selected_index = 0
        self._controls = SearchControls()
        self._stage_states = {stage.id: "pending" for stage in STAGES}
        self._stage_details: dict[str, str] = {}
        self._progress_visibility_token = 0
        self._progress_clear_handle = None
        try:
            self._chat_settings = chat_module.load_settings()
            self._chat_settings_error = None
        except chat_module.ChatConfigurationError as error:
            self._chat_settings = chat_module.ChatSettings.defaults()
            self._chat_settings_error = str(error)
        self._chat_sessions: dict[ChatSessionKey, ChatSession] = {}
        self._active_chat_session_key: ChatSessionKey | None = None
        self._chat_client = chat_module.ChatClient()
        self._chat_loading_settings = False
        self._chat_form_provider = self._chat_settings.active_provider
        self._chat_spinner_active = False
        self._chat_spinner_frame = 0
        self._chat_error_message: str | None = None
        self._chat_error_session_key: ChatSessionKey | None = None
        self._chat_error_provider: chat_module.ProviderSettings | None = None
        self._chat_chunk_lock = threading.Lock()
        self._chat_pending_chunks: list[tuple[ChatSessionKey, str]] = []
        self._chat_chunk_flush_scheduled = False
        self._accepting = False
        self._sound_mode = False
        self._sound_miss: str | None = None
        self.query = TextArea(prompt=lambda: "sound> " if self._sound_mode else "> ", multiline=False, height=1, style="class:query", focus_on_click=True, complete_while_typing=False, completer=ThreadedCompleter(DaemonCompleter(self._fetch_suggestions)))
        self.sort_field = TrackingRadioList(SORT_CHOICES, default=None, select_on_focus=True, on_change=self._schedule_search)
        self.category_field = TrackingRadioList(CATEGORY_CHOICES, default=None, select_on_focus=True, on_change=self._schedule_search)
        self.syllables_field = TextArea(prompt="Syllables: ", multiline=False, height=1)
        self.vowel_field = TextArea(prompt="Primary vowel: ", multiline=False, height=1)
        self.rhymes_field = TextArea(prompt="Rhymes with: ", multiline=False, height=1)
        self.sounds_field = TextArea(prompt="Sounds like: ", multiline=False, height=1)
        self.meter_field = TextArea(prompt="Meter: ", multiline=False, height=1)
        self.chat_header = Label(text="")
        self.chat_transcript_control = ChatTranscriptControl(self._active_chat_turns)
        self.chat_transcript = MouseScrollableWindow(
            content=self.chat_transcript_control,
            wrap_lines=False,
            right_margins=[ProportionalScrollbarMargin()],
            always_hide_cursor=True,
        )
        self.chat_input = TextArea(prompt="You: ", multiline=True, height=Dimension(min=1, preferred=3, max=6), wrap_lines=True)
        self.chat_input_label = Label(text="Message · Enter sends · Ctrl-J newline", style="class:muted")
        self.chat_undo_button = FooterButton("Ctrl-Z", "Undo", self._undo_chat)
        self.chat_retry_button = FooterButton("Ctrl-Y", "Retry", self._retry_chat)
        self.chat_actions = VSplit(
            [self.chat_undo_button, self.chat_retry_button],
            padding=1,
            height=1,
        )
        self.chat_provider_field = TrackingRadioList(
            tuple((provider, provider.title()) for provider in chat_module.SUPPORTED_PROVIDERS),
            default=self._chat_settings.active_provider,
            select_on_focus=True,
            on_change=self._change_chat_provider,
        )
        active_chat_provider = self._active_chat_provider()
        self.chat_model_field = TextArea(prompt="Model: ", text=active_chat_provider.model, multiline=False, height=1)
        self.chat_endpoint_field = TextArea(prompt="Endpoint: ", text=active_chat_provider.base_url, multiline=False, height=1)
        self.chat_api_key_field = TextArea(prompt="API key: ", text=active_chat_provider.api_key or "", password=True, multiline=False, height=1)
        self.chat_known_models = Label(text="")
        self.results_control = ResultsControl(
            lambda: self._rows,
            lambda: self._selected_index,
            self._move_selection_from_mouse,
            self._select_result_from_mouse,
        )
        self.results = Window(content=self.results_control, wrap_lines=False, right_margins=[ProportionalScrollbarMargin()], always_hide_cursor=True)
        self.preview_control = WordWrappedControl()
        self.preview = MouseScrollableWindow(content=self.preview_control, wrap_lines=False, right_margins=[ProportionalScrollbarMargin()], always_hide_cursor=True)
        self.progress = Label(text="", dont_extend_height=True, wrap_lines=False)
        self.progress_container = ConditionalContainer(self.progress, Condition(lambda: bool(self.progress.text)))
        self.chat_progress = Label(text="", style="class:muted", dont_extend_height=True, wrap_lines=False)
        self.chat_error_text = Label(text="", wrap_lines=True)
        self.chat_error_retry_button = Button(text="Retry", handler=self._retry_from_error_popup)
        self.chat_error_dismiss_button = Button(text="Dismiss", handler=self._dismiss_chat_error)
        self.chat_error_dialog = Dialog(
            title="Chat request failed",
            body=self.chat_error_text,
            buttons=[self.chat_error_retry_button, self.chat_error_dismiss_button],
            width=Dimension(min=42, preferred=64, max=76),
        )
        self.function_key_buttons = tuple(
            FooterButton(
                action.key,
                action.button_label,
                handler=lambda key=action.key: self._invoke_function_key(key),
            )
            for action in ACTIONS
            if action.key.startswith("F")
        )
        self.function_key_bar = VSplit(self.function_key_buttons, padding=1, height=1)
        self.active_filters = Label(text="sort: relevance  category: all", style="class:muted")
        self.status = Label(text="", style="class:muted")
        self.status_container = ConditionalContainer(self.status, Condition(lambda: bool(self.status.text)))
        self.controls_section = HairlineSection(
            HSplit([self.sort_field, self.category_field, self.syllables_field, self.vowel_field, self.rhymes_field, self.sounds_field, self.meter_field], padding=0),
            "Search controls — arrows choose Sort and Category",
        )
        self.results_section = HairlineSection(self.results, "Results", width=Dimension(weight=3))
        self.preview_section = HairlineSection(self.preview, "Preview", width=Dimension(weight=2))
        self.side_by_side_panes = VSplit(
            [
                self.results_section,
                ConditionalContainer(self.preview_section, Condition(lambda: self._show_preview)),
            ],
            padding=1,
            height=Dimension(weight=1),
        )
        self.stacked_panes = HSplit(
            [
                HairlineSection(self.results, "Results", height=Dimension(weight=3)),
                ConditionalContainer(
                    HairlineSection(self.preview, "Preview", height=Dimension(weight=2)),
                    Condition(lambda: self._show_preview),
                ),
            ],
            padding=1,
            height=Dimension(weight=1),
        )
        panes = DynamicContainer(self._panes_for_current_terminal_width)
        self.chat_known_models_container = ConditionalContainer(
            self.chat_known_models,
            Condition(lambda: self._chat_settings.active_provider == "gemini"),
        )
        self.chat_settings_frame = HairlineSection(
            HSplit([self.chat_provider_field, self.chat_model_field, self.chat_endpoint_field, self.chat_api_key_field, self.chat_known_models_container], padding=0),
            "Chat provider settings — ↑/↓ provider · Tab fields · F5 saves locally",
        )
        chat_conversation = ConditionalContainer(
            HSplit([
                self.chat_header,
                self.chat_transcript,
                self.chat_actions,
                self.chat_input_label,
                self.chat_input,
            ], padding=1),
            Condition(lambda: not self._show_chat_settings),
        )
        self.chat_section = HairlineSection(
            HSplit([
                chat_conversation,
                ConditionalContainer(self.chat_settings_frame, Condition(lambda: self._show_chat_settings)),
            ], padding=1),
            "Writing assistant",
            height=Dimension(weight=1),
        )
        sound_mode = Condition(lambda: self._sound_mode)
        self.sound_button = FooterButton("Ctrl-S", "Sound Match", self._toggle_sound_mode)
        self.spelling_button = FooterButton("Ctrl-S", "Spell Match", self._toggle_sound_mode)
        query_row = VSplit(
            [
                self.query,
                ConditionalContainer(
                    Label("no sound match", style="class:muted", dont_extend_width=True),
                    Condition(self._current_word_has_no_sound_match),
                ),
                ConditionalContainer(
                    VSplit([
                        ConditionalContainer(self.sound_button, ~sound_mode),
                        ConditionalContainer(self.spelling_button, sound_mode),
                    ]),
                    Condition(lambda: get_app().output.get_size().columns >= SOUND_BUTTON_MIN_COLUMNS),
                ),
            ],
            padding=1,
            height=1,
        )
        self.query_section = HairlineSection(query_row, "revdict")
        self.help_control = MarkdownControl()
        self.help_control.markdown = build_help_text()
        self.help = MouseScrollableWindow(
            content=self.help_control,
            wrap_lines=False,
            right_margins=[ProportionalScrollbarMargin()],
            always_hide_cursor=True,
        )
        self.help_section = HairlineSection(self.help, "Help")
        self.root = HSplit([
            self.query_section, self.active_filters,
            ConditionalContainer(panes, Condition(lambda: not (self._show_chat or self._show_chat_settings))),
            ConditionalContainer(self.chat_section, Condition(lambda: self._show_chat or self._show_chat_settings)),
            ConditionalContainer(self.controls_section, Condition(lambda: self._show_controls)),
            ConditionalContainer(self.help_section, Condition(lambda: self._show_help)),
            self.status_container,
            self.progress_container,
            ConditionalContainer(self.chat_progress, Condition(lambda: self._chat_spinner_active)),
            self.function_key_bar,
        ], padding=0)
        bindings = KeyBindings()
        @bindings.add("f1")
        def toggle_help(event): self._invoke_function_key("F1")
        @bindings.add("f2")
        def toggle_controls(event): self._invoke_function_key("F2")
        @bindings.add("f3")
        def toggle_preview(event): self._invoke_function_key("F3")
        @bindings.add("f4")
        def toggle_chat(event): self._invoke_function_key("F4")
        @bindings.add("f5")
        def toggle_chat_settings(event): self._invoke_function_key("F5")
        chat_mode = Condition(lambda: self._show_chat and not self._show_chat_settings)
        @bindings.add("c-z", filter=chat_mode)
        def undo_chat(event): self._undo_chat()
        @bindings.add("c-y", filter=chat_mode)
        def retry_chat(event): self._retry_chat()
        @bindings.add("tab", filter=Condition(lambda: self._show_chat_settings))
        def next_chat_setting(event): self._focus_chat_setting(1)
        @bindings.add("s-tab", filter=Condition(lambda: self._show_chat_settings))
        def previous_chat_setting(event): self._focus_chat_setting(-1)
        @bindings.add("c-r")
        def cycle_sort(event):
            values = [value for value, _ in SORT_CHOICES]; current = self.sort_field.current_value
            self.sort_field.current_value = values[(values.index(current) + 1) % len(values)]
            self._schedule_search(); event.app.invalidate()
        @bindings.add("c-n")
        def next_result(event): self._move_selection(1); event.app.invalidate()
        @bindings.add("c-p")
        def previous_result(event): self._move_selection(-1); event.app.invalidate()
        @bindings.add("enter", filter=Condition(lambda: self.application.layout.current_window == self.query.window))
        def accept_or_copy(event): self._accept_or_copy(); event.app.invalidate()
        @bindings.add("c-s", filter=Condition(lambda: self.application.layout.current_window == self.query.window))
        def toggle_sound_mode(event): self._toggle_sound_mode()
        @bindings.add("c-o", filter=Condition(lambda: self.application.layout.current_window == self.query.window))
        def copy_selected_link(event): self._copy_selected_link(); event.app.invalidate()
        @bindings.add("tab", filter=Condition(lambda: self.application.layout.current_window == self.query.window and self.query.control.buffer.complete_state is not None))
        def complete_next_tab(event): self._navigate_completion(1); event.app.invalidate()
        @bindings.add("s-tab", filter=Condition(lambda: self.application.layout.current_window == self.query.window and self.query.control.buffer.complete_state is not None))
        def complete_prev_tab(event): self._navigate_completion(-1); event.app.invalidate()
        @bindings.add("down", filter=Condition(lambda: self.application.layout.current_window == self.query.window and self.query.control.buffer.complete_state is not None))
        def complete_down(event): self._navigate_completion(1); event.app.invalidate()
        @bindings.add("up", filter=Condition(lambda: self.application.layout.current_window == self.query.window and self.query.control.buffer.complete_state is not None))
        def complete_up(event): self._navigate_completion(-1); event.app.invalidate()
        @bindings.add("enter", filter=Condition(lambda: self.application.layout.current_window == self.chat_input.window))
        def send_chat(event): self._send_chat()
        # Unbound, prompt-toolkit replays Ctrl-J as Enter, which would send the draft.
        @bindings.add("c-j", filter=Condition(lambda: self.application.layout.current_window == self.chat_input.window))
        def insert_chat_newline(event): event.current_buffer.newline(copy_margin=False)
        @bindings.add("escape", eager=True)
        def clear_or_exit(event):
            self._clear_or_exit()
        @bindings.add("c-c")
        def quit_ui(event): self.close()
        self.application = Application(
            layout=Layout(
                FloatContainer(
                    content=self.root,
                    floats=[
                        Float(
                            xcursor=True, ycursor=True, transparent=True,
                            content=CompletionsMenu(
                                max_height=16, scroll_offset=1,
                                extra_filter=has_focus(self.query.control) & has_completions,
                            ),
                        ),
                        Float(
                            content=ConditionalContainer(
                                self.chat_error_dialog,
                                Condition(lambda: self._chat_error_message is not None),
                            ),
                            z_index=20,
                        ),
                    ],
                ),
                focused_element=self.query,
            ),
            key_bindings=bindings,
            style=Style.from_dict(self.theme.styles),
            full_screen=True,
            mouse_support=True,
            color_depth=self.theme.color_depth,
        )
        # A bare Escape is otherwise delayed for 500ms while prompt-toolkit
        # waits to see whether it begins an Alt/terminal escape sequence.
        self.application.ttimeoutlen = 0.01
        self._controller = DebouncedSearchController(
            self._search_executor,
            self._receive_result,
            self._receive_error,
            on_progress=self._receive_progress,
            debounce_seconds=0.2,
            callback_scheduler=self._schedule_on_ui_thread,
        )
        self._chat_controller = chat_module.ChatController(
            self._execute_chat,
            lambda result: self._schedule_on_ui_thread(lambda: self._receive_chat_answer(result)),
            lambda error: self._schedule_on_ui_thread(lambda: self._receive_chat_error(error)),
        )
        self._update_chat_header()
        self._update_chat_known_models()
        self.query.buffer.on_text_changed += lambda _buffer: self._schedule_search()
        for item in (self.syllables_field, self.vowel_field, self.rhymes_field, self.sounds_field, self.meter_field):
            item.buffer.on_text_changed += lambda _buffer: self._schedule_search()

    def _progress_fragments(self):
        return [("bold", format_progress_line(self._stage_states, self._stage_details))]

    def _reset_progress(self) -> None:
        self._progress_visibility_token += 1
        if self._progress_clear_handle is not None:
            self._progress_clear_handle.cancel()
            self._progress_clear_handle = None
        self._stage_states = {stage.id: "pending" for stage in STAGES}
        self._stage_details = {}
        self.progress.text = self._progress_fragments()

    def _clear_completed_progress(self, token: int) -> None:
        if token != self._progress_visibility_token:
            return
        self._progress_clear_handle = None
        self.progress.text = []
        self.application.invalidate()

    def _schedule_completed_progress_clear(self) -> None:
        token = self._progress_visibility_token
        loop = self.application.loop
        if loop is not None:
            self._progress_clear_handle = loop.call_later(3, self._clear_completed_progress, token)

    def _hide_progress(self) -> None:
        self._progress_visibility_token += 1
        if self._progress_clear_handle is not None:
            self._progress_clear_handle.cancel()
            self._progress_clear_handle = None
        self.progress.text = []

    def _invoke_function_key(self, key: str) -> None:
        if key == "F1":
            self._toggle_navigation_mode("help")
        elif key == "F2":
            self._toggle_navigation_mode("controls")
        elif key == "F3":
            if self._navigation_mode() != "results":
                self._set_navigation_mode("results")
            self._show_preview = not self._show_preview
        elif key == "F4":
            self._toggle_chat()
        elif key == "F5":
            self._toggle_chat_settings()
        self.application.invalidate()

    def run(self) -> None:
        self.application.run()

    def close(self) -> None:
        self._chat_spinner_active = False
        if self._progress_clear_handle is not None:
            self._progress_clear_handle.cancel()
            self._progress_clear_handle = None
        self._controller.close()
        self._chat_controller.close()
        if self.application.future is not None:
            self.application.exit()

    def _clear_or_exit(self) -> None:
        if self._chat_error_message is not None:
            self._dismiss_chat_error()
        elif self._navigation_mode() != "results":
            self._set_navigation_mode("results")
            self.application.invalidate()
        elif self.query.control.buffer.complete_state is not None:
            self.query.control.buffer.cancel_completion()
        elif self.query.text:
            self.query.text = ""
        else:
            self.close()

    def _schedule_on_ui_thread(self, callback: Callable[[], None]) -> None:
        loop = self.application.loop
        if loop is not None:
            loop.call_soon_threadsafe(callback)

    def _read_controls(self) -> SearchControls:
        syllables = None
        if text := self.syllables_field.text.strip():
            try: syllables = int(text)
            except ValueError as error: raise ValidationError("Syllables must be a whole number.") from error
        return SearchControls(sort_mode=self.sort_field.current_value, category=self.category_field.current_value, syllables=syllables, primary_vowel=self.vowel_field.text.strip().upper() or None, rhymes_with=self.rhymes_field.text.strip() or None, sounds_like=self.sounds_field.text.strip() or None, meter=self.meter_field.text.strip() or None)

    def _fetch_suggestions(self, word: str, limit: int) -> list[str]:
        """Fetch the dropdown for the active mode; runs on the completer's thread."""
        while True:
            sound_mode = self._sound_mode
            suggestions = (daemon.send_sounds_like if sound_mode else daemon.send_autocomplete)(word, limit)
            # prompt-toolkit ignores a completion request made while another is
            # running, so a mode switched mid-lookup has to be honoured here.
            if sound_mode == self._sound_mode:
                break
        self._sound_miss = word if sound_mode and not suggestions else None
        self.application.invalidate()
        return suggestions

    def _current_word_has_no_sound_match(self) -> bool:
        return self._sound_mode and self._sound_miss is not None and self.query.text.split()[-1:] == [self._sound_miss]

    def _toggle_sound_mode(self) -> None:
        self._sound_mode = not self._sound_mode
        self.application.layout.focus(self.query)
        buf = self.query.control.buffer
        lookup_running = buf.complete_state is not None and not buf.complete_state.completions
        if buf.text and not lookup_running:
            buf.complete_state = None
            buf.start_completion()
        self.application.invalidate()

    def _schedule_search(self) -> None:
        query = self.query.text.strip()
        if not query:
            self._sound_mode = False
            self._controller.clear(); self._rows = []; self._selected_index = 0; self.preview_control.fragments = []
            self._hide_progress(); self.status.text = ""; self.application.invalidate(); return
        self._rows = []; self._selected_index = 0; self._render_selection()
        try:
            controls = self._read_controls(); controls.validate()
        except ValidationError as error:
            self._controller.clear()
            self.status.text = f"Invalid filter: {error}"; self.application.invalidate(); return
        self._controls = controls; self._set_active_filters(); self._reset_progress()
        self.status.text = "Searching…"; self._controller.request(query, controls)
        buf = self.query.control.buffer
        if not self._accepting and buf.complete_state is None and get_app().loop is not None:
            buf.start_completion()
        self.application.invalidate()

    def _set_active_filters(self) -> None:
        active = [f"sort: {self._controls.sort_mode or 'relevance'}", f"category: {self._controls.category or 'all'}"]
        for item in fields(SearchControls):
            value = getattr(self._controls, item.name)
            if value is not None and item.name not in {"sort_mode", "category"}: active.append(f"{item.name.replace('_', ' ')}: {value}")
        self.active_filters.text = "  ".join(active)

    def _receive_progress(self, event: dict) -> None:
        self._stage_states[event["id"]] = event["state"]
        if detail := event.get("detail"):
            self._stage_details[event["id"]] = detail
        self.progress.text = self._progress_fragments()
        self.application.invalidate()

    def _receive_result(self, result: dict) -> None:
        self._rows = self._result_rows(result); self._selected_index = 0
        self.status.text = f"{len(self._rows)} result{'s' if len(self._rows) != 1 else ''}"; self._render_selection(); self._schedule_completed_progress_clear(); self.application.invalidate()

    def _receive_error(self, error: Exception) -> None:
        self.status.text = f"Search error: {error}"; self.application.invalidate()

    def _panes_for_width(self, columns: int):
        return self.stacked_panes if columns <= COMPACT_PANE_MAX_COLUMNS else self.side_by_side_panes

    def _panes_for_current_terminal_width(self):
        application = getattr(self, "application", None)
        if application is None:
            return self.side_by_side_panes
        return self._panes_for_width(application.output.get_size().columns)

    @staticmethod
    def _result_rows(result: dict) -> list[dict]:
        rows = []
        exact_match = result.get("exact_match")
        if exact_match and exact_match.get("senses"):
            sense = exact_match["senses"][0]
            rows.append({"headword": exact_match["headword"], "pos": sense["pos"], "definition": sense["definition"], "stress": sense.get("stress"), "label": sense["label"], "emotion_display": sense.get("emotion_display", sense["label"]), "polarity": sense["polarity"], "synonyms": sense.get("synonyms") or [], "examples": sense.get("examples") or [], "relevance": 100})
        rows.extend(result.get("candidates") or [])
        return rows

    def _move_selection(self, step: int) -> None:
        if self._rows:
            self._selected_index = max(0, min(len(self._rows) - 1, self._selected_index + step)); self._render_selection()

    def _move_selection_from_mouse(self, step: int) -> None:
        self._move_selection(step)
        self.application.invalidate()

    def _select_result_from_mouse(self, index: int) -> None:
        if self._rows:
            self._selected_index = max(0, min(len(self._rows) - 1, index))
            self._render_selection()
            self.application.invalidate()

    def _render_selection(self) -> None:
        self.preview_control.reset_scroll()
        if self._rows:
            candidate = self._rows[self._selected_index]
            fragments = candidate_preview_fragments(
                candidate,
                no_color=self.theme.no_color,
            )
            query = self.query.text.strip()
            if query:
                fragments.extend(onelook_link_fragments(candidate["headword"]))
            self.preview_control.fragments = fragments
        else:
            self.preview_control.fragments = []
        if self._show_chat:
            context = self._current_chat_context()
            if context is not None:
                self._activate_chat_session(context)
        self._update_chat_header()

    def _active_chat_provider(self) -> chat_module.ProviderSettings:
        return self._chat_settings.providers[self._chat_settings.active_provider]

    def _current_chat_context(self) -> chat_module.LexicalContext | None:
        if not self._rows:
            return None
        row = self._rows[self._selected_index]
        return chat_module.LexicalContext(self.query.text.strip() or "(no search query)", row["headword"], row["definition"], row["pos"])

    @property
    def _active_chat_session(self) -> ChatSession:
        assert self._active_chat_session_key is not None
        return self._chat_sessions[self._active_chat_session_key]

    def _active_chat_turns(self) -> list[ChatTurn]:
        if self._active_chat_session_key is None:
            return []
        return self._active_chat_session.turns

    def _activate_chat_session(self, context: chat_module.LexicalContext) -> ChatSessionKey:
        key = ChatSessionKey.from_context(context) if self._chat_per_word else GLOBAL_CHAT_KEY
        sense = ChatSessionKey.from_context(context)
        previous_key = self._active_chat_session_key
        if previous_key is not None and previous_key != key:
            self._chat_sessions[previous_key].draft = self.chat_input.text
        bootstrap = chat_module.lexical_bootstrap(context)
        session = self._chat_sessions.get(key)
        if session is None:
            session = self._chat_sessions[key] = ChatSession(
                bootstrap=bootstrap,
                history=[],
                draft=chat_module.default_writing_prompt(context),
                draft_sense=sense,
            )
        session.bootstrap = bootstrap
        if key == previous_key:
            # A global session is reused for every sense: refresh the draft only
            # when the sense changes, not when the query text changes. In
            # per-word mode each sense already has its own draft.
            if session.draft_sense != sense:
                session.draft_sense = sense
                session.draft = chat_module.default_writing_prompt(context)
                self.chat_input.text = session.draft
                self.chat_input.buffer.cursor_position = len(self.chat_input.text)
            return key
        self._active_chat_session_key = key
        self._render_chat_transcript(follow=True)
        self.chat_input.text = session.draft
        self.chat_input.buffer.cursor_position = len(self.chat_input.text)
        return key

    def _sync_active_chat_transcript(self) -> None:
        if self._active_chat_session_key is None:
            return
        self._render_chat_transcript()

    def _update_chat_header(self) -> None:
        provider = self._active_chat_provider()
        context = self._current_chat_context()
        header = [("class:muted", f"Provider: {provider.provider} · Model: {provider.model}")]
        if context is None:
            header.append(("class:muted", " · Select a result to add lexical context"))
        else:
            header.extend([
                ("class:muted", " · Context: "),
                ("class:result.headword", context.headword),
                ("class:result.pos", f" ({context.part_of_speech})"),
            ])
        self.chat_header.text = header

    def _update_chat_known_models(self) -> None:
        if self._chat_settings.active_provider != "gemini":
            self.chat_known_models.text = ""
            return
        models = self._chat_settings.gemini_models
        self.chat_known_models.text = "Cached Gemini models: " + (", ".join(models) if models else "none — run chat-config --provider gemini --test")

    def _navigation_mode(self) -> str:
        if self._show_chat_settings:
            return "settings"
        if self._show_chat:
            return "chat"
        if self._show_help:
            return "help"
        if self._show_controls:
            return "controls"
        return "results"

    def _save_active_chat_draft(self) -> None:
        if self._active_chat_session_key is not None:
            self._active_chat_session.draft = self.chat_input.text

    def _set_navigation_mode(self, mode: str) -> None:
        """Switch between mutually exclusive TUI panels and restore focus."""
        current = self._navigation_mode()
        if current == "settings" and mode != "settings":
            self._save_chat_provider_form()
            chat_module.save_settings(self._chat_settings)
            self.status.text = "Chat provider settings saved locally."
        if current == "chat" and mode != "chat":
            self._save_active_chat_draft()

        self._show_help = False
        self._show_controls = False
        self._show_chat = False
        self._show_chat_settings = False

        if mode == "help":
            self._show_help = True
            self.application.layout.focus(self.query)
        elif mode == "controls":
            self._show_controls = True
            self.application.layout.focus(self.sort_field)
        elif mode == "chat":
            self._show_chat = True
            context = self._current_chat_context()
            if context is not None:
                self._activate_chat_session(context)
            else:
                self.status.text = "Select a result first; chat will then include its definition."
            self.application.layout.focus(self.chat_input)
        elif mode == "settings":
            self._show_chat_settings = True
            self._load_chat_provider_form()
            self.application.layout.focus(self.chat_endpoint_field)
        elif mode == "results":
            self.application.layout.focus(self.query)
        else:
            raise ValueError(f"Unknown navigation mode: {mode}")
        self._update_chat_header()

    def _toggle_navigation_mode(self, mode: str) -> None:
        target = "results" if self._navigation_mode() == mode else mode
        self._set_navigation_mode(target)

    def _toggle_chat(self) -> None:
        self._toggle_navigation_mode("chat")
        self.application.invalidate()

    def _change_chat_provider(self) -> None:
        if self._chat_loading_settings:
            return
        self._save_chat_provider_form()
        self._chat_settings.active_provider = self.chat_provider_field.current_value
        self._load_chat_provider_form()

    def _load_chat_provider_form(self) -> None:
        provider = self._active_chat_provider()
        self._chat_form_provider = provider.provider
        self._chat_loading_settings = True
        try:
            self.chat_provider_field.current_value = provider.provider
            self.chat_model_field.text = provider.model
            self.chat_endpoint_field.text = provider.base_url
            self.chat_api_key_field.text = provider.api_key or ""
            for field in (self.chat_model_field, self.chat_endpoint_field, self.chat_api_key_field):
                field.buffer.cursor_position = len(field.text)
        finally:
            self._chat_loading_settings = False
        self._update_chat_header()
        self._update_chat_known_models()

    def _save_chat_provider_form(self) -> None:
        provider_name = self._chat_form_provider
        old = self._chat_settings.providers[provider_name]
        self._chat_settings.providers[provider_name] = chat_module.ProviderSettings(
            provider_name,
            self.chat_endpoint_field.text.strip(),
            self.chat_model_field.text.strip(),
            old.api_key_env,
            self.chat_api_key_field.text.strip() or None,
        )
        self._chat_settings.active_provider = provider_name

    def _toggle_chat_settings(self) -> None:
        if self._navigation_mode() == "settings":
            target = "chat" if self._chat_visible_before_settings else "results"
            self._set_navigation_mode(target)
        else:
            self._chat_visible_before_settings = self._navigation_mode() == "chat"
            self._set_navigation_mode("settings")
        self.application.invalidate()

    def _focus_chat_setting(self, step: int) -> None:
        fields = (self.chat_endpoint_field, self.chat_model_field, self.chat_api_key_field, self.chat_provider_field)
        current = self.application.layout.current_window
        index = next((number for number, field in enumerate(fields) if field.window == current), 0)
        self.application.layout.focus(fields[(index + step) % len(fields)])

    def _show_chat_error(
        self,
        key: ChatSessionKey | None,
        provider: chat_module.ProviderSettings,
        error: Exception,
    ) -> None:
        detail = str(error)
        if provider.provider == "gemini" and "HTTP 503" in detail:
            message = (
                "Gemini is temporarily unavailable (HTTP 503).\n\n"
                "Your message is still in this conversation. Retry it now or dismiss this message."
            )
        else:
            message = (
                f"{provider.provider.title()} could not complete the request.\n\n{detail}\n\n"
                "Your message is still in this conversation and can be retried."
            )
        self._chat_error_message = message
        self._chat_error_session_key = key
        self._chat_error_provider = provider
        self.chat_error_text.text = message
        self.application.layout.focus(self.chat_error_retry_button)

    def _dismiss_chat_error(self) -> None:
        self._chat_error_message = None
        self._chat_error_session_key = None
        self._chat_error_provider = None
        self.chat_error_text.text = ""
        self.application.layout.focus(self.chat_input if self._show_chat else self.query)
        self.application.invalidate()

    def _retry_from_error_popup(self) -> None:
        key = self._chat_error_session_key
        provider = self._chat_error_provider
        self._dismiss_chat_error()
        self._retry_chat(key=key, provider=provider)

    @staticmethod
    def _bootstrap_pending(session: ChatSession) -> bool:
        last_bootstrapped = next(
            (text for role, text in reversed(session.history)
             if role == "user" and text.startswith(chat_module.LEXICAL_BOOTSTRAP_INTRO)),
            None,
        )
        if last_bootstrapped is None:
            return True
        return (
            last_bootstrapped != session.bootstrap
            and not last_bootstrapped.startswith(f"{session.bootstrap}\n\nUser request:\n")
        )

    @staticmethod
    def _history_before_last_exchange(session: ChatSession) -> list[tuple[str, str]]:
        history = list(session.history)
        if history and history[-1][0] == "assistant":
            history.pop()
        if history and history[-1][0] == "user":
            history.pop()
        return history

    @staticmethod
    def _last_user_turn_index(session: ChatSession) -> int | None:
        return next(
            (index for index in range(len(session.turns) - 1, -1, -1)
             if session.turns[index].role == "user"),
            None,
        )

    def _undo_chat(self) -> None:
        if self._chat_controller.busy:
            self.status.text = "Wait for the current response before undoing it."
            self.application.invalidate()
            return
        if self._active_chat_session_key is None:
            self.status.text = "There is no chat turn to undo."
            self.application.invalidate()
            return
        session = self._active_chat_session
        user_index = self._last_user_turn_index(session)
        if user_index is None:
            self.status.text = "There is no chat turn to undo."
            self.application.invalidate()
            return
        user_turn = session.turns[user_index]
        session.history = self._history_before_last_exchange(session)
        session.turns = session.turns[:user_index]
        session.streamed_answer = ""
        session.draft = user_turn.text
        self.chat_input.text = user_turn.text
        self.chat_input.buffer.cursor_position = len(user_turn.text)
        self._render_chat_transcript(follow=True)
        self.status.text = "Last chat turn restored to the message box."
        self.application.invalidate()

    def _retry_chat(
        self,
        key: ChatSessionKey | None = None,
        provider: chat_module.ProviderSettings | None = None,
    ) -> None:
        if self._chat_controller.busy:
            self.status.text = "Chat is still responding; wait before retrying."
            self.application.invalidate()
            return
        key = self._active_chat_session_key if key is None else key
        if key is None:
            self.status.text = "There is no chat turn to retry."
            self.application.invalidate()
            return
        session = self._chat_sessions[key]
        user_index = self._last_user_turn_index(session)
        if user_index is None:
            self.status.text = "There is no chat turn to retry."
            self.application.invalidate()
            return
        user_turn = session.turns[user_index]
        request_message = user_turn.request_text or user_turn.text
        prior_history = self._history_before_last_exchange(session)
        request = (key, provider or self._active_chat_provider(), list(prior_history), request_message)
        if not self._chat_controller.send(request):
            self.status.text = "Chat is still responding; wait before retrying."
            self.application.invalidate()
            return
        # A new request supersedes any older failure popup; keeping it open
        # would let its Retry button target a different exchange.
        self._dismiss_chat_error()
        session.history = [*prior_history, ("user", request_message)]
        session.turns = session.turns[:user_index + 1]
        self._begin_chat_response(key)
        self.status.text = "Retrying the last chat response…"
        self.application.invalidate()

    def _send_chat(self) -> None:
        context = self._current_chat_context()
        message = self.chat_input.text.strip()
        if context is None:
            self.status.text = "Select a result before sending a chat message."
        elif not message:
            self.status.text = "Write a message before sending it."
        elif self._chat_controller.busy:
            self.status.text = "Chat is still responding; wait before sending another message."
        else:
            key = self._activate_chat_session(context)
            session = self._active_chat_session
            request_message = f"{session.bootstrap}\n\nUser request:\n{message}" if self._bootstrap_pending(session) else message
            request = (key, self._active_chat_provider(), list(session.history), request_message)
            if not self._chat_controller.send(request):
                self.status.text = "Write a message before sending it."
                self.application.invalidate()
                return
            # An older error popup must not survive a newer request, or its
            # Retry button would act on the newest exchange instead.
            self._dismiss_chat_error()
            session.history.append(("user", request_message))
            self._append_chat_turn("You", message, key, request_text=request_message)
            self._begin_chat_response(key)
            session.draft = ""
            self.chat_input.text = ""
            self.status.text = "Writing assistant is responding…"
        self.application.invalidate()

    def _execute_chat(self, request: tuple[ChatSessionKey, chat_module.ProviderSettings, list[tuple[str, str]], str]) -> tuple[ChatSessionKey, str]:
        key, provider, history, message = request
        try:
            answer = self._chat_client.stream(provider, history, message, lambda chunk: self._queue_chat_chunk(key, chunk))
        except Exception as error:
            raise ChatSessionRequestError(key, provider, error) from error
        return key, answer

    def _receive_chat_answer(self, result: tuple[ChatSessionKey, str]) -> None:
        key, answer = result
        self._flush_chat_chunks()
        session = self._chat_sessions[key]
        session.history.append(("assistant", answer))
        assistant_turn = next(
            (turn for turn in reversed(session.turns) if turn.role == "assistant"),
            None,
        )
        if assistant_turn is not None:
            assistant_turn.text = answer
            assistant_turn.pending = False
            assistant_turn.error = None
        if key == self._active_chat_session_key:
            self._sync_active_chat_transcript()
        self._stop_chat_spinner()
        self.status.text = "Chat response received."
        self.application.invalidate()

    def _receive_chat_error(self, error: Exception) -> None:
        key = error.key if isinstance(error, ChatSessionRequestError) else self._active_chat_session_key
        provider = error.provider if isinstance(error, ChatSessionRequestError) else self._active_chat_provider()
        original_error = error.original_error if isinstance(error, ChatSessionRequestError) else error
        if key is None:
            self.status.text = "Chat request failed."
            self._stop_chat_spinner()
            self._show_chat_error(key, provider, original_error)
            self.application.invalidate()
            return
        self._flush_chat_chunks()
        session = self._chat_sessions[key]
        assistant_turn = next(
            (turn for turn in reversed(session.turns) if turn.role == "assistant"),
            None,
        )
        if assistant_turn is not None:
            assistant_turn.pending = False
            assistant_turn.error = str(original_error)
        if key == self._active_chat_session_key:
            self._sync_active_chat_transcript()
        self._stop_chat_spinner()
        self.status.text = "Chat request failed."
        self._show_chat_error(key, provider, original_error)
        self.application.invalidate()

    def _append_chat_turn(
        self,
        speaker: str,
        text: str,
        key: ChatSessionKey | None = None,
        *,
        request_text: str | None = None,
    ) -> None:
        key = self._active_chat_session_key if key is None else key
        if key is None:
            return
        session = self._chat_sessions[key]
        role = "user" if speaker.casefold() in {"you", "user"} else "assistant"
        session.turns.append(ChatTurn(role, text, request_text=request_text))
        if key == self._active_chat_session_key:
            self._sync_active_chat_transcript()

    def _render_chat_transcript(self, *, follow: bool = False) -> None:
        """Pin to the bottom while following; `follow=True` resumes following."""
        if follow:
            self.chat_transcript_control.follow = True
        if self.chat_transcript_control.follow:
            self.chat_transcript_control.set_cursor_line(1_000_000)

    def _begin_chat_response(self, key: ChatSessionKey) -> None:
        session = self._chat_sessions[key]
        session.streamed_answer = ""
        session.turns.append(ChatTurn("assistant", "", pending=True))
        if key == self._active_chat_session_key:
            self._render_chat_transcript(follow=True)
        self._chat_spinner_active = True
        self._chat_spinner_frame = 0
        self.chat_progress.text = "⠋ Writing assistant · streaming"
        if self.application.loop is not None:
            self.application.create_background_task(self._animate_chat_spinner())

    async def _animate_chat_spinner(self) -> None:
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        while self._chat_spinner_active:
            self.chat_progress.text = f"{frames[self._chat_spinner_frame % len(frames)]} Writing assistant · streaming"
            self._chat_spinner_frame += 1
            self.application.invalidate()
            await asyncio.sleep(0.12)

    def _stop_chat_spinner(self) -> None:
        self._chat_spinner_active = False
        self.chat_progress.text = ""

    def _queue_chat_chunk(self, key: ChatSessionKey, chunk: str) -> None:
        """Coalesce network chunks to at most one terminal redraw every 33 ms."""
        if not chunk:
            return
        with self._chat_chunk_lock:
            self._chat_pending_chunks.append((key, chunk))
            if self._chat_chunk_flush_scheduled:
                return
            self._chat_chunk_flush_scheduled = True
        self._schedule_on_ui_thread(self._schedule_chat_chunk_flush)

    def _schedule_chat_chunk_flush(self) -> None:
        loop = self.application.loop
        if loop is None:
            return
        loop.call_later(1 / 30, self._flush_chat_chunks)

    def _flush_chat_chunks(self) -> None:
        with self._chat_chunk_lock:
            chunks = self._chat_pending_chunks
            self._chat_pending_chunks = []
            self._chat_chunk_flush_scheduled = False
        if not chunks:
            return
        by_session: dict[ChatSessionKey, list[str]] = {}
        for key, chunk in chunks:
            by_session.setdefault(key, []).append(chunk)
        for key, session_chunks in by_session.items():
            session = self._chat_sessions[key]
            text = "".join(session_chunks)
            session.streamed_answer += text
            assistant_turn = next(
                (turn for turn in reversed(session.turns) if turn.role == "assistant"),
                None,
            )
            if assistant_turn is not None:
                assistant_turn.text += text
        if self._active_chat_session_key in by_session:
            self._sync_active_chat_transcript()
        self.application.invalidate()

    def _navigate_completion(self, delta: int) -> None:
        """Move the completion highlight without replacing text inline."""
        buf = self.query.control.buffer
        state = buf.complete_state
        if state is None or not state.completions:
            return
        N = len(state.completions)
        index = state.complete_index
        if index is None:
            index = 0 if delta > 0 else N - 1
        else:
            index = (index + delta) % N
        state.go_to_index(index)
        buf.on_completions_changed.fire()

    def _accept_or_copy(self) -> None:
        """Accept the highlighted autocomplete suggestion, or copy the selected result."""
        buf = self.query.control.buffer
        state = buf.complete_state
        if state is not None and state.completions:
            completion = state.current_completion
            if completion is None:
                completion = state.completions[0]
            self._accepting = True
            replaced = buf.text[:len(buf.text) + completion.start_position]
            buf.text = replaced + completion.text
            buf.cursor_position = len(buf.text)
            buf.complete_state = None
            self._accepting = False
            self._sound_mode = False
        else:
            self._copy_selected()

    def _copy_selected(self) -> None:
        if self._rows:
            from revdict.cli import _run_copy_selection
            headword = self._rows[self._selected_index]["headword"]; _run_copy_selection(headword); self.status.text = f"Copied: {headword}"

    def _copy_selected_link(self) -> None:
        if self._rows:
            from revdict.cli import _is_remote_session, _run_copy_selection

            headword = self._rows[self._selected_index]["headword"]
            url = onelook.build_result_url(headword)
            _run_copy_selection(url)
            if _is_remote_session():
                self.status.text = f"Copied link over SSH: {headword}"
            elif onelook.open_url(url):
                self.status.text = f"Copied and opened: {headword}"
            else:
                self.status.text = f"Copied link; browser did not open: {headword}"


def run(*, truecolor: bool | None = None, chat_per_word: bool = False) -> None:
    from revdict.cli import _get_search_result_with_progress
    execute = lambda query, on_progress=lambda _event: None, **kwargs: _get_search_result_with_progress(query, LIVE_TUI_TOP_N, on_progress, **kwargs)
    ui = NativeTui(execute, chat_per_word=chat_per_word) if truecolor is None else NativeTui(execute, truecolor=truecolor, chat_per_word=chat_per_word)
    ui.run()
