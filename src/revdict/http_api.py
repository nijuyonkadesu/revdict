"""Small stdlib HTTP adapter for the warm revdict search service."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Literal, NoReturn, cast
from urllib.parse import parse_qs, urlsplit

from revdict import category, sort
from revdict.phonetics import ARPABET_VOWELS, is_valid_meter_pattern
from revdict.picker import matched_sense_text
from revdict.spelling import SpellingDecision, SpellingResolver


API_VERSION = "v1"
QUERY_PATH = "/v1/query"
DEFAULT_HTTP_HOST = "0.0.0.0"
DEFAULT_HTTP_PORT = 8787
DEFAULT_RESULT_LIMIT = 10
MAX_RESULT_LIMIT = 100
MAX_QUERY_LENGTH = 2048
MAX_PHONETIC_TARGET_LENGTH = 128
MAX_METER_LENGTH = 64

_OPTIONAL_PARAMETERS = frozenset(
    {
        "limit",
        "sort",
        "category",
        "syllables",
        "primary_vowel",
        "rhymes_with",
        "sounds_like",
        "meter",
    }
)
_ALLOWED_PARAMETERS = _OPTIONAL_PARAMETERS | {"q"}


@dataclass(frozen=True)
class SearchOptions:
    """Search controls exposed as HTTP query parameters."""

    sort_mode: str | None = None
    category: str | None = None
    syllables: int | None = None
    primary_vowel: str | None = None
    rhymes_with: str | None = None
    sounds_like: str | None = None
    meter: str | None = None

    def as_search_kwargs(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QueryRequest:
    """Validated representation of one ``GET /v1/query`` request."""

    query: str
    limit: int
    options: SearchOptions

    @classmethod
    def from_query_string(cls, raw_query: str) -> "QueryRequest":
        return _parse_query_request(raw_query)


@dataclass(frozen=True)
class EmotionResponse:
    label: str | None
    display: str | None
    polarity: str | None


@dataclass(frozen=True)
class ResultResponse:
    headword: str
    part_of_speech: str | None
    definition: str | None
    examples: tuple[str, ...]
    synonyms: tuple[str, ...]
    relevance: int
    emotion: EmotionResponse
    matched_sense: str | None = None
    matched_definition: str | None = None
    matched_pos: str | None = None

    @classmethod
    def from_search_item(
        cls,
        item: Mapping[str, Any],
        *,
        headword: str,
        relevance: int,
    ) -> "ResultResponse":
        label = item.get("label")
        return cls(
            headword=headword,
            part_of_speech=item.get("pos"),
            definition=item.get("definition"),
            examples=tuple(item.get("examples") or ()),
            synonyms=tuple(item.get("synonyms") or ()),
            relevance=relevance,
            emotion=EmotionResponse(
                label=label,
                display=item.get("emotion_display", label),
                polarity=item.get("polarity"),
            ),
            matched_sense=matched_sense_text(item),
            matched_definition=item.get("matched_definition"),
            matched_pos=item.get("matched_pos"),
        )


@dataclass(frozen=True)
class CorrectionSuggestionResponse:
    word: str
    distance: int


@dataclass(frozen=True)
class CorrectionResponse:
    applied: bool
    original: str
    replacement: str | None
    suggestions: tuple[CorrectionSuggestionResponse, ...]

    @classmethod
    def from_decision(
        cls,
        original: str,
        decision: SpellingDecision,
    ) -> "CorrectionResponse":
        return cls(
            applied=decision.applied,
            original=original,
            replacement=decision.replacement,
            suggestions=tuple(
                CorrectionSuggestionResponse(candidate.word, candidate.distance)
                for candidate in decision.candidates
            ),
        )


@dataclass(frozen=True)
class QueryResponse:
    api_version: str
    query: str
    resolved_query: str
    mode: Literal["definition", "reverse"]
    count: int
    correction: CorrectionResponse | None
    results: tuple[ResultResponse, ...]


@dataclass(frozen=True)
class ErrorDetail:
    code: str
    message: str


@dataclass(frozen=True)
class ErrorResponse:
    error: ErrorDetail


ResponseModel = QueryResponse | ErrorResponse
SearchFunction = Callable[..., Mapping[str, Any]]


class APIError(ValueError):
    def __init__(self, status: HTTPStatus, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.detail = ErrorDetail(code=code, message=message)


def http_bind_from_env(environ: Mapping[str, str] | None = None) -> tuple[str, int]:
    environ = os.environ if environ is None else environ
    host = environ.get("REVDICT_HTTP_HOST", DEFAULT_HTTP_HOST).strip()
    if not host:
        raise ValueError("REVDICT_HTTP_HOST must not be empty")
    raw_port = environ.get("REVDICT_HTTP_PORT", str(DEFAULT_HTTP_PORT)).strip()
    try:
        port = int(raw_port)
    except ValueError as error:
        raise ValueError("REVDICT_HTTP_PORT must be an integer") from error
    if not 1 <= port <= 65535:
        raise ValueError("REVDICT_HTTP_PORT must be between 1 and 65535")
    return host, port


def _reject(
    code: str,
    message: str,
    status: HTTPStatus = HTTPStatus.BAD_REQUEST,
) -> NoReturn:
    raise APIError(status, code, message)


def _single(parameters: dict[str, list[str]], name: str) -> str | None:
    values = parameters.get(name)
    if values is None:
        return None
    if len(values) != 1:
        _reject("duplicate_parameter", f"The {name} parameter may be specified only once.")
    return values[0]


def _optional_text(
    parameters: dict[str, list[str]],
    name: str,
    *,
    maximum_length: int | None = None,
) -> str | None:
    value = _single(parameters, name)
    if value is None:
        return None
    value = value.strip()
    if not value:
        _reject("invalid_parameter", f"The {name} parameter must not be empty.")
    if maximum_length is not None and len(value) > maximum_length:
        _reject(
            "invalid_parameter",
            f"The {name} parameter must be at most {maximum_length} characters.",
        )
    return value


def _parse_query_request(raw_query: str) -> QueryRequest:
    for index, character in enumerate(raw_query):
        if character == "%" and (
            index + 2 >= len(raw_query)
            or any(
                value not in "0123456789abcdefABCDEF"
                for value in raw_query[index + 1:index + 3]
            )
        ):
            _reject(
                "invalid_parameters",
                "Malformed percent-encoding in query parameters.",
            )
    try:
        parameters = parse_qs(
            raw_query,
            keep_blank_values=True,
            strict_parsing=True,
            encoding="utf-8",
            errors="strict",
            max_num_fields=len(_ALLOWED_PARAMETERS) + 1,
        )
    except (UnicodeDecodeError, ValueError) as error:
        _reject("invalid_parameters", f"Malformed query parameters: {error}")

    unknown = sorted(set(parameters) - _ALLOWED_PARAMETERS)
    if unknown:
        _reject("unknown_parameter", f"Unknown query parameter: {unknown[0]}")

    raw_text = _single(parameters, "q")
    if raw_text is None:
        _reject("missing_query", "The q parameter is required.")
    query = raw_text.strip()
    if not query:
        _reject("invalid_query", "The q parameter must not be empty.")
    if len(query) > MAX_QUERY_LENGTH:
        _reject(
            "invalid_query",
            f"The q parameter must be at most {MAX_QUERY_LENGTH} characters.",
        )

    raw_limit = _single(parameters, "limit")
    if raw_limit is None:
        limit = DEFAULT_RESULT_LIMIT
    else:
        try:
            limit = int(raw_limit)
        except ValueError:
            _reject("invalid_limit", "The limit parameter must be an integer.")
        if not 1 <= limit <= MAX_RESULT_LIMIT:
            _reject(
                "invalid_limit",
                f"The limit parameter must be between 1 and {MAX_RESULT_LIMIT}.",
            )

    sort_mode = _optional_text(parameters, "sort")
    if sort_mode is not None and sort_mode not in sort.SORT_MODES:
        _reject("invalid_sort", f"Unknown sort mode: {sort_mode}")

    requested_category = _optional_text(parameters, "category")
    if requested_category is not None and requested_category not in category.CATEGORIES:
        _reject("invalid_category", f"Unknown category: {requested_category}")

    raw_syllables = _single(parameters, "syllables")
    syllables = None
    if raw_syllables is not None:
        try:
            syllables = int(raw_syllables)
        except ValueError:
            _reject("invalid_syllables", "The syllables parameter must be an integer.")
        if syllables < 0:
            _reject("invalid_syllables", "The syllables parameter must not be negative.")

    primary_vowel = _optional_text(parameters, "primary_vowel")
    if primary_vowel is not None:
        primary_vowel = primary_vowel.upper()
        if primary_vowel not in ARPABET_VOWELS:
            _reject("invalid_primary_vowel", f"Unknown ARPAbet vowel: {primary_vowel}")

    rhymes_with = _optional_text(
        parameters,
        "rhymes_with",
        maximum_length=MAX_PHONETIC_TARGET_LENGTH,
    )
    sounds_like = _optional_text(
        parameters,
        "sounds_like",
        maximum_length=MAX_PHONETIC_TARGET_LENGTH,
    )
    meter = _optional_text(parameters, "meter", maximum_length=MAX_METER_LENGTH)
    if meter is not None and not is_valid_meter_pattern(meter):
        _reject("invalid_meter", "The meter parameter may contain only '/' and 'x'.")

    return QueryRequest(
        query=query,
        limit=limit,
        options=SearchOptions(
            sort_mode=sort_mode,
            category=requested_category,
            syllables=syllables,
            primary_vowel=primary_vowel,
            rhymes_with=rhymes_with,
            sounds_like=sounds_like,
            meter=meter,
        ),
    )


class QueryService:
    """Translate stable HTTP requests onto the existing search contract."""

    def __init__(
        self,
        search_fn: SearchFunction,
        search_lock: AbstractContextManager[Any],
        spelling_resolver: SpellingResolver | None = None,
    ) -> None:
        self._search_fn = search_fn
        self._search_lock = search_lock
        self._spelling_resolver = spelling_resolver

    def execute(self, request: QueryRequest) -> QueryResponse:
        decision = (
            self._spelling_resolver.resolve(request.query)
            if self._spelling_resolver is not None
            else None
        )
        resolved_query = (
            decision.replacement
            if decision is not None and decision.replacement is not None
            else request.query
        )
        with self._search_lock:
            raw = self._search_fn(
                resolved_query,
                top_n=request.limit,
                **request.options.as_search_kwargs(),
            )

        exact = raw.get("exact_match")
        mode: Literal["definition", "reverse"]
        if exact is not None and exact.get("senses"):
            results = (
                ResultResponse.from_search_item(
                    exact["senses"][0],
                    headword=exact["headword"],
                    relevance=100,
                ),
            )
            mode = "definition"
        else:
            results = tuple(
                ResultResponse.from_search_item(
                    candidate,
                    headword=candidate["headword"],
                    relevance=candidate["relevance"],
                )
                for candidate in raw.get("candidates", [])[:request.limit]
            )
            mode = "reverse"
        correction = (
            CorrectionResponse.from_decision(request.query, decision)
            if decision is not None
            else None
        )
        return QueryResponse(
            api_version=API_VERSION,
            query=request.query,
            resolved_query=resolved_query,
            mode=mode,
            count=len(results),
            correction=correction,
            results=results,
        )


class RevdictHTTPServer(HTTPServer):
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], query_service: QueryService) -> None:
        self.query_service = query_service
        super().__init__(address, RevdictHTTPRequestHandler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(15.0)
        return connection, address


class RevdictHTTPRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "revdict-http/1"

    def _send_json(
        self,
        status: HTTPStatus,
        payload: ResponseModel,
        *,
        include_body: bool = True,
        allow: str | None = None,
    ) -> None:
        encoded = json.dumps(
            asdict(payload),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self.send_response(status.value)
        if allow is not None:
            self.send_header("Allow", allow)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded) if include_body else 0))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if include_body:
            self.wfile.write(encoded)

    def _send_error(self, error: APIError) -> None:
        self._send_json(
            error.status,
            ErrorResponse(error.detail),
        )

    def do_GET(self) -> None:
        target = urlsplit(self.path)
        if target.path != QUERY_PATH:
            self._send_error(
                APIError(HTTPStatus.NOT_FOUND, "not_found", "Endpoint not found.")
            )
            return
        try:
            request = QueryRequest.from_query_string(target.query)
            service = cast(RevdictHTTPServer, self.server).query_service
            response = service.execute(request)
        except APIError as error:
            self._send_error(error)
            return
        except ValueError as error:
            self._send_error(
                APIError(HTTPStatus.BAD_REQUEST, "invalid_search", str(error))
            )
            return
        except Exception:
            self._send_error(
                APIError(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    "internal_error",
                    "The search request could not be completed.",
                )
            )
            return
        self._send_json(HTTPStatus.OK, response)

    def _method_not_allowed(self, *, include_body: bool = True) -> None:
        payload = ErrorResponse(
            ErrorDetail(
                code="method_not_allowed",
                message="Only GET is supported.",
            )
        )
        self._send_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            payload,
            include_body=include_body,
            allow="GET",
        )

    def do_HEAD(self) -> None:
        self._method_not_allowed(include_body=False)

    do_POST = _method_not_allowed
    do_PUT = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_OPTIONS = _method_not_allowed
    do_TRACE = _method_not_allowed
    do_CONNECT = _method_not_allowed

    def log_message(self, _format: str, *_args: Any) -> None:
        # Queries can contain private prose. Do not emit access-log URLs into
        # the long-lived daemon log; startup and handler failures remain logged
        # by the daemon itself.
        return


def create_http_server(
    host: str,
    port: int,
    query_service: QueryService,
) -> RevdictHTTPServer:
    return RevdictHTTPServer((host, port), query_service)
