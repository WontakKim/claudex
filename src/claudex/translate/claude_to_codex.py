"""Translate Anthropic Messages API requests into Codex Responses API payloads.

Ported (and trimmed) from CLIProxyAPI's codex/claude request translator:
- system prompt and mid-conversation system messages -> "developer" role input messages
- text/image/document/tool_use/tool_result/thinking content blocks -> Responses input items
- Claude tools -> function tools with 64-char-safe names and normalized JSON schemas
- Anthropic's server-side web_search tool -> the Codex web_search tool
- thinking.budget_tokens -> reasoning.effort

Content the private Codex backend cannot receive raises TranslationError
instead of being dropped, so nothing a client sent silently disappears.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from typing import Any

from .server_tool_history import normalize_server_tool_history
from .tool_protocol import ToolProtocolError, ToolState, compile_tool_state, stable_tool_name
from .thought_signature import (
    decode_call_signature_carrier,
    is_call_signature_carrier,
)

# OpenAI Responses API limit for tool names and call ids.
_NAME_LIMIT = 64

# Codex reasoning signatures are Fernet tokens; anything else (e.g. a genuine
# Anthropic thinking signature replayed by the client) must not be sent upstream.
_GPT_REASONING_SIGNATURE_RE = re.compile(r"^gAAAA[A-Za-z0-9_=-]+$")

# Claude Code prepends billing attribution system text that has no value upstream.
_CLAUDE_ATTRIBUTION_PREFIX = "x-anthropic-billing-header:"

_CLAUDE_WEB_SEARCH_TOOL_TYPES = frozenset({"web_search_20250305", "web_search_20260209"})

# thinking.budget_tokens upper bounds per effort level, mirroring CLIProxyAPI.
_EFFORT_BUDGET_THRESHOLDS = (
    (512, "minimal"),
    (1024, "low"),
    (8192, "medium"),
    (24576, "high"),
)

_SESSION_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_OID, "claudex-gateway:session")

# The only document form the private Codex backend has been verified to accept.
_SUPPORTED_DOCUMENT_MEDIA_TYPE = "application/pdf"


class TranslationError(Exception):
    """Raised when mapped request content cannot be represented upstream.

    Serving paths surface this as invalid_request_error before transport.
    """


def is_gpt_reasoning_signature(signature: str) -> bool:
    return bool(_GPT_REASONING_SIGNATURE_RE.match(signature))


def shorten_tool_name(name: str) -> str:
    """Return the same callable name regardless of the loaded tool subset."""
    return stable_tool_name(name)


def build_tool_name_shortening_map(claude_request: dict[str, Any]) -> dict[str, str]:
    """Map declared and historical names without allocating order-dependent aliases."""
    try:
        return compile_tool_state(claude_request).name_map
    except ToolProtocolError as exc:
        raise TranslationError(str(exc)) from exc


def shorten_call_id(call_id: str) -> str:
    """Keep tool call ids within the Responses API limit with a stable hash suffix."""
    if len(call_id) <= _NAME_LIMIT:
        return call_id
    digest = hashlib.sha256(call_id.encode()).hexdigest()[:16]
    suffix = "_" + digest
    return call_id[: _NAME_LIMIT - len(suffix)] + suffix


def derive_session_id(claude_request: dict[str, Any]) -> str:
    """Derive a stable prompt-cache/session id from Claude Code request metadata."""
    metadata = claude_request.get("metadata")
    user_id = metadata.get("user_id") if isinstance(metadata, dict) else None
    if isinstance(user_id, str) and user_id:
        return str(uuid.uuid5(_SESSION_ID_NAMESPACE, user_id))
    return str(uuid.uuid4())


# Claude Code emits ECMAScript u-mode regexes whose \p{...} Unicode property
# escapes the Codex upstream rejects with "'<pattern>' is not a 'regex'"
# (its validator behaves like Python's re module, which does not accept
# property escapes; that is inferred from the upstream error, not verified
# against its implementation). These four categories are small closed sets
# that expand exactly into explicit codepoint ranges; any other property
# fails fast here instead of weakening or dropping the constraint.
_SUPPORTED_PROPERTY_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})

_PROPERTY_CLASS_FRAGMENTS: dict[str, str] | None = None

# Exact-JS-equivalent replacements for the constructs whose bare Python re
# meaning diverges from ECMAScript u mode: the u-mode dot excludes every
# line terminator, and \d/\w (and their negations) stay ASCII-only even in
# u mode, while Python's are Unicode-aware.
_DOT_CLASS = "[^\\n\\r\\u2028\\u2029]"
_STRICT_END_ANCHOR = "$(?![\\s\\S])"
_ATOM_SHORTHANDS = {
    "d": "[0-9]",
    "D": "[^0-9]",
    "w": "[0-9A-Za-z_]",
    "W": "[^0-9A-Za-z_]",
}
_CLASS_SHORTHANDS = {"d": "0-9", "w": "0-9A-Za-z_"}

# Matches the flag list of a scoped or bare inline flag group, e.g. the
# "s" in "(?s:" or the "i-m" in "(?i-m)" -- the group body up to the ':' or
# ')' must consist solely of letters and at most one dash.
_INLINE_FLAG_GROUP = re.compile(r"[a-zA-Z]+(?:-[a-zA-Z]+)?[:)]")

# Reference instructions at schema positions. A renamed patternProperties
# key can dangle any of them: same-resource targets arrive not only as
# '#/...' fragments but as percent-encoded fragments, absolute or relative
# URIs with a fragment, and $dynamicRef/$recursiveRef address keys the same
# way, so a rename plus any reference instruction fails fast rather than
# guessing locality from the URI spelling.
_REFERENCE_KEYWORDS = frozenset({"$ref", "$dynamicRef", "$recursiveRef"})

# JSON Schema keywords whose values are subschemas. The sanitizer descends
# only through these, which is what tells schema positions apart from literal
# example/default/const/enum data and from object properties that merely
# happen to be named "pattern".
_SUBSCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "definitions", "$defs", "dependencies", "dependentSchemas"}
)
_SUBSCHEMA_LIST_KEYWORDS = frozenset(
    {"allOf", "anyOf", "oneOf", "items", "prefixItems"}
)
_SUBSCHEMA_KEYWORDS = frozenset(
    {
        "additionalProperties",
        "additionalItems",
        # "items" also appears in _SUBSCHEMA_LIST_KEYWORDS: draft-07 lets it
        # hold a single schema (here) or its older tuple form, an array of
        # schemas (there).
        "items",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "contains",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
)


def _escape_codepoint_for_class(codepoint: int) -> str:
    if codepoint <= 0xFF:
        return f"\\x{codepoint:02x}"
    if codepoint <= 0xFFFF:
        return f"\\u{codepoint:04x}"
    # Astral codepoints stay as raw literal characters: the fixed-width \U
    # escape is valid for Python's re but not for ECMAScript u mode.
    return chr(codepoint)


def _class_text_for_range(start: int, end: int) -> str:
    low = _escape_codepoint_for_class(start)
    if start == end:
        return low
    return f"{low}-{_escape_codepoint_for_class(end)}"


def _property_class_fragment(category: str) -> str:
    """Character-class text covering one supported Unicode general category.

    Built once per process from the runtime Unicode database (a ~0.16 s scan
    that also finds the astral Cf codepoints, e.g. the plane-14 tag
    characters). BMP codepoints use fixed-width hex escapes so the fragment
    stays unambiguous next to literal hex-digit text in the surrounding
    pattern; astral codepoints are raw literal characters (see
    _escape_codepoint_for_class).
    """
    global _PROPERTY_CLASS_FRAGMENTS
    if _PROPERTY_CLASS_FRAGMENTS is None:
        codepoints: dict[str, list[int]] = {
            name: [] for name in _SUPPORTED_PROPERTY_CATEGORIES
        }
        for codepoint in range(0x110000):
            # Surrogates are Cs and never belong to the supported categories.
            if 0xD800 <= codepoint <= 0xDFFF:
                continue
            name = unicodedata.category(chr(codepoint))
            if name in codepoints:
                codepoints[name].append(codepoint)
        fragments: dict[str, str] = {}
        for name, found in codepoints.items():
            pieces: list[str] = []
            start = previous = None
            for codepoint in found:
                if previous is not None and codepoint == previous + 1:
                    previous = codepoint
                    continue
                if start is not None:
                    pieces.append(_class_text_for_range(start, previous))
                start = previous = codepoint
            if start is not None:
                pieces.append(_class_text_for_range(start, previous))
            fragments[name] = "".join(pieces)
        _PROPERTY_CLASS_FRAGMENTS = fragments
    return _PROPERTY_CLASS_FRAGMENTS[category]


def _read_property_name(pattern: str, escape_index: int) -> tuple[str, int]:
    """Read the property name after \\p or \\P at escape_index and return it
    with the index just past the escape."""
    start = escape_index + 2
    length = len(pattern)
    if start < length and pattern[start] == "{":
        closing = pattern.find("}", start)
        if closing != -1:
            return pattern[start + 1 : closing], closing + 1
    elif start < length:
        return pattern[start], start + 1
    raise TranslationError(
        f"tool schema regex {pattern!r} contains a malformed "
        "Unicode property escape"
    )


def _divergent_construct_error(pattern: str, construct: str) -> TranslationError:
    return TranslationError(
        f"tool schema regex {pattern!r} uses {construct}, whose ECMAScript "
        "u-mode and Python re meanings diverge, so it cannot be translated "
        "for regex compatibility"
    )


def _has_property_escape(pattern: str) -> bool:
    """Report whether the pattern holds a real \\p/\\P escape.

    The scan is escape-aware: a doubled backslash makes the following p or P
    literal text, not an escape. Patterns without a real escape must return
    from translation untouched and unjudged, so no divergent-construct
    rejection may run for them.
    """
    index = 0
    length = len(pattern)
    while index < length:
        if pattern[index] == "\\":
            if index + 1 >= length:
                return False
            if pattern[index + 1] in ("p", "P"):
                return True
            index += 2
            continue
        index += 1
    return False


def _translate_regex_unicode_properties(pattern: str) -> str:
    """Rewrite ECMAScript \\p{...} property escapes into Python re classes.

    An escape-aware scan decides first: a pattern whose \\p/\\P text is only
    literal (behind an escaped backslash) returns byte-identical and is never
    judged against the grammar below. A real property escape outside a
    character class becomes a bracketed class (same atom-level precedence);
    inside one, its codepoints are spliced into the class. Because a
    rewritten pattern keeps running under Python re while the original ran
    under a u-mode engine, the other constructs whose two meanings differ
    are either rewritten to an exact equivalent (the dot, \\d/\\w shorthands,
    the end anchor) or rejected (whitespace shorthands, word boundaries,
    negated shorthands in classes, surrogate escapes, empty classes, numeric
    backreferences, inline flag groups): rewriting only part of a pattern
    would silently change what it accepts. Unsupported or malformed escapes
    raise TranslationError, and the rewritten pattern is compile-checked so
    a broken translation can never reach the upstream. Constructs valid in
    only one engine (a JS named group, a Python (?P<name>) group or \\U
    escape) are left to that compile check or pass through with their
    original, undefined cross-engine semantics.
    """
    if not _has_property_escape(pattern):
        return pattern
    pieces: list[str] = []
    index = 0
    length = len(pattern)
    in_class = False
    while index < length:
        char = pattern[index]
        if char == "\\":
            if index + 1 >= length:
                pieces.append(char)
                break
            escaped = pattern[index + 1]
            if escaped not in ("p", "P"):
                if escaped.isdigit() and escaped != "0":
                    # A backreference to a group that did not participate
                    # matches empty in JavaScript but fails in Python re.
                    raise _divergent_construct_error(
                        pattern, f"the numeric backreference \\{escaped}"
                    )
                if escaped in ("s", "S"):
                    # JS \s is a fixed WhiteSpace+LineTerminator set;
                    # Python's is Unicode-aware with no compact overlap.
                    raise _divergent_construct_error(
                        pattern, f"the shorthand \\{escaped}"
                    )
                if escaped in ("b", "B") and not in_class:
                    # Word boundaries are ASCII-based in JS but Unicode-aware
                    # in Python; inside a class \b is a backspace in both.
                    raise _divergent_construct_error(
                        pattern, f"the word boundary \\{escaped}"
                    )
                if escaped in ("D", "W") and in_class:
                    # Negated shorthands inside a class have no equivalent
                    # class text in Python re.
                    raise _divergent_construct_error(
                        pattern, f"the negated shorthand \\{escaped}"
                    )
                if escaped in _ATOM_SHORTHANDS:
                    pieces.append(
                        _CLASS_SHORTHANDS[escaped]
                        if in_class
                        else _ATOM_SHORTHANDS[escaped]
                    )
                    index += 2
                    continue
                if escaped == "u":
                    hex_digits = pattern[index + 2 : index + 6]
                    if len(hex_digits) == 4:
                        try:
                            code_unit = int(hex_digits, 16)
                        except ValueError:
                            code_unit = -1
                        if 0xD800 <= code_unit <= 0xDFFF:
                            # JS treats these escapes as UTF-16 code units
                            # that pair up into astral characters; Python
                            # treats them as lone surrogate characters.
                            raise _divergent_construct_error(
                                pattern, "a surrogate escape"
                            )
                    pieces.append(char)
                    pieces.append(escaped)
                    index += 2
                    continue
                pieces.append(char)
                pieces.append(escaped)
                index += 2
                continue
            property_name, index = _read_property_name(pattern, index)
            if escaped == "P":
                raise TranslationError(
                    f"tool schema regex {pattern!r} uses the negated Unicode "
                    "property escape "
                    f"\\P{{{property_name}}}, which cannot be translated for "
                    "regex compatibility"
                )
            if property_name not in _SUPPORTED_PROPERTY_CATEGORIES:
                raise TranslationError(
                    f"tool schema regex {pattern!r} uses the Unicode property "
                    f"escape \\p{{{property_name}}}; only \\p{{Cc}}, \\p{{Cf}}, "
                    "\\p{Zl} and \\p{Zp} can be translated for regex "
                    "compatibility"
                )
            fragment = _property_class_fragment(property_name)
            pieces.append(fragment if in_class else f"[{fragment}]")
            continue
        if not in_class and char == "[":
            if pattern[index + 1 : index + 2] == "]":
                # JS: a never-matching empty class; Python: a literal ].
                raise _divergent_construct_error(pattern, "an empty class []")
            if (
                pattern[index + 1 : index + 2] == "^"
                and pattern[index + 2 : index + 3] == "]"
            ):
                # JS: any character; Python: an unterminated set.
                raise _divergent_construct_error(
                    pattern, "a negated empty class [^]"
                )
            in_class = True
        elif in_class and char == "]":
            in_class = False
        elif char == "$" and not in_class:
            # Python's $ also matches before one trailing newline; the u-mode
            # original without the m flag does not.
            pieces.append(_STRICT_END_ANCHOR)
            index += 1
            continue
        elif char == "." and not in_class:
            pieces.append(_DOT_CLASS)
            index += 1
            continue
        elif (
            char == "("
            and not in_class
            and pattern[index + 1 : index + 2] == "?"
            and _INLINE_FLAG_GROUP.match(pattern, index + 2)
        ):
            # Inline flags change what the dot or the anchors mean
            # (dotAll includes \\n; JavaScript multiline line terminators
            # include \\r and U+2028/U+2029 while Python's include only \\n),
            # and bare forms like (?m) are not even JavaScript-valid.
            raise _divergent_construct_error(pattern, "an inline flag group")
        pieces.append(char)
        index += 1
    translated = "".join(pieces)
    try:
        re.compile(translated)
    except (re.error, OverflowError, RecursionError, ValueError) as exc:
        # re.compile can raise beyond re.error: OverflowError for a
        # repetition count at or beyond the compiler's repetition limit
        # (_sre.MAXREPEAT), ValueError for a repetition-count literal past
        # the interpreter's decimal string conversion limit, and
        # RecursionError for deeply nested groups.
        raise TranslationError(
            f"tool schema regex {pattern!r} cannot be translated into a "
            f"regex the configured backend accepts: {exc}"
        ) from exc
    return translated


class _SchemaRewriteState:
    """Effects accumulated while rewriting one tool schema.

    renamed_keys records patternProperties keys as (original, translated)
    pairs. has_reference reports a reference instruction ($ref,
    $dynamicRef, $recursiveRef) at a schema position -- its target may be
    anywhere, including a renamed key via a plain, percent-encoded,
    absolute or relative URI. Literal default/example values are data, not
    references the validator follows, and the walk never enters them.
    """

    def __init__(self) -> None:
        self.renamed_keys: list[tuple[str, str]] = []
        self.has_reference = False


def _sanitize_schema_patterns(node: Any, state: _SchemaRewriteState) -> Any:
    """Translate \\p{...} escapes in regexes at schema positions only.

    Nodes are rebuilt only when something below them changed, so the caller's
    input is never mutated and schemas without property escapes pass through
    untouched. patternProperties key rewrites and schema-position local $ref
    values are recorded in state so the caller can guard the pointers
    against the renames.
    """
    if not isinstance(node, dict):
        return node
    changed = False
    sanitized: dict[str, Any] = {}
    for key, value in node.items():
        if key in _REFERENCE_KEYWORDS:
            state.has_reference = True
        sanitized_value = value
        if key == "pattern" and isinstance(value, str):
            sanitized_value = _translate_regex_unicode_properties(value)
        elif key == "patternProperties" and isinstance(value, dict):
            # patternProperties keys are regexes too, unlike properties keys.
            # Two different keys can map onto the same translated key, which
            # would silently drop one subschema, so that must fail fast.
            if len(value) > 1:
                translated_keys = {
                    _translate_regex_unicode_properties(sub_key)
                    if isinstance(sub_key, str)
                    else sub_key
                    for sub_key in value
                }
                if len(translated_keys) != len(value):
                    raise TranslationError(
                        "tool schema patternProperties keys collide after "
                        "regex translation, which would drop a subschema"
                    )
            translated: dict[Any, Any] = {}
            for sub_key, sub_value in value.items():
                translated_key = sub_key
                if isinstance(sub_key, str):
                    translated_key = _translate_regex_unicode_properties(sub_key)
                    if translated_key != sub_key:
                        state.renamed_keys.append((sub_key, translated_key))
                translated[translated_key] = _sanitize_schema_patterns(
                    sub_value, state
                )
            sanitized_value = translated if translated != value else value
        elif key in _SUBSCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            sanitized_map = {
                sub_key: _sanitize_schema_patterns(sub_value, state)
                for sub_key, sub_value in value.items()
            }
            sanitized_value = sanitized_map if sanitized_map != value else value
        elif key in _SUBSCHEMA_LIST_KEYWORDS and isinstance(value, list):
            sanitized_list = [
                _sanitize_schema_patterns(item, state) for item in value
            ]
            sanitized_value = sanitized_list if sanitized_list != value else value
        elif key in _SUBSCHEMA_KEYWORDS and isinstance(value, (dict, list)):
            sanitized_value = _sanitize_schema_patterns(value, state)
        if sanitized_value is not value:
            changed = True
        sanitized[key] = sanitized_value
    return sanitized if changed else node


def normalize_tool_schema_regex(schema: Any) -> Any:
    """Translate supported Unicode regexes without normalizing schema shape.

    Only regex-bearing JSON Schema positions are examined. Schema keywords,
    provider extensions, and literal default/example data remain untouched,
    and non-object schemas pass through unchanged.
    """
    state = _SchemaRewriteState()
    sanitized = _sanitize_schema_patterns(schema, state)
    if state.renamed_keys and state.has_reference:
        # A renamed patternProperties key invalidates any reference whose
        # target addresses the old key -- plain or percent-encoded fragment,
        # absolute or relative URI, $dynamicRef or $recursiveRef -- and
        # deciding which references are safe would need URI resolution
        # machinery, so refuse the combination instead.
        raise TranslationError(
            "tool schema patternProperties keys were rewritten for regex "
            "compatibility, but the schema also holds a reference instruction "
            "($ref, $dynamicRef or $recursiveRef) whose target may be a "
            "renamed key"
        )
    return sanitized


def _normalize_tool_parameters(
    schema: Any, *, codex_regex_compat: bool = False
) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    normalized = {key: value for key, value in schema.items() if key != "$schema"}
    normalized.setdefault("type", "object")
    if normalized.get("type") == "object" and "properties" not in normalized:
        normalized["properties"] = {}
    if not codex_regex_compat:
        # Regex translation is Codex-specific: other Responses backends may
        # validate patterns with a JavaScript engine that accepts \p{...}
        # natively, so their schemas pass through verbatim.
        return normalized
    return normalize_tool_schema_regex(normalized)



def build_function_validation_schemas(tool_state: ToolState, payload: dict[str, Any]) -> dict[str, dict]:
    """Retain local dialect declarations on the prepared upstream schemas."""
    declarations = {
        tool_state.name_map[tool["name"]]: tool.get("input_schema")
        for tool in tool_state.tools
    }
    schemas = {}
    for tool in payload.get("tools", []):
        if tool.get("type") != "function":
            continue
        schema = dict(tool["parameters"])
        declared = declarations.get(tool["name"])
        if isinstance(declared, dict) and "$schema" in declared:
            schema["$schema"] = declared["$schema"]
        schemas[tool["name"]] = schema
    return schemas


def _image_url(source: dict[str, Any]) -> str | None:
    if source.get("type") == "url":
        url = source.get("url")
        return url if isinstance(url, str) else None
    data = source.get("data") or source.get("base64")
    if not data:
        return None
    media_type = source.get("media_type") or source.get("mime_type") or "application/octet-stream"
    return f"data:{media_type};base64,{data}"


def _translate_system_prompt(system: Any) -> dict[str, Any] | None:
    texts: list[str] = []

    def append_text(text: str) -> None:
        if text and not text.lstrip().startswith(_CLAUDE_ATTRIBUTION_PREFIX):
            texts.append(text)

    if isinstance(system, str):
        append_text(system)
    elif isinstance(system, list):
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                append_text(block.get("text", ""))

    if not texts:
        return None
    return {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": text} for text in texts],
    }


def _translate_tool_result_output(
    content: Any, *, is_error: bool = False
) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return f"[tool error] {content}" if is_error else content
    if not isinstance(content, list):
        result = "" if content is None else str(content)
        return f"[tool error] {result}" if is_error else result

    items: list[dict[str, Any]] = []
    if is_error:
        items.append({"type": "input_text", "text": "[tool error]"})
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            items.append({"type": "input_text", "text": block.get("text", "")})
        elif block.get("type") == "image":
            image_url = _image_url(block.get("source") or {})
            if image_url:
                items.append({"type": "input_image", "image_url": image_url})
        elif block.get("type") == "document":
            raise TranslationError(
                "document blocks inside tool_result content are not supported "
                "on mapped Codex models"
            )
    return items if items else ""


def _translate_document_block(block: dict[str, Any], role: str) -> dict[str, Any]:
    """Translate a base64 PDF document block into a Responses input_file.

    Only the verified-accepted form is translated; everything else is
    rejected so no document silently disappears from the conversation."""
    if role != "user":
        raise TranslationError(
            f"document blocks are only supported in user messages, not {role!r} messages"
        )
    citations = block.get("citations")
    if isinstance(citations, dict) and citations.get("enabled"):
        raise TranslationError("document citations are not supported on mapped Codex models")
    source = block.get("source")
    source_type = source.get("type") if isinstance(source, dict) else None
    media_type = source.get("media_type") if isinstance(source, dict) else None
    if source_type != "base64" or media_type != _SUPPORTED_DOCUMENT_MEDIA_TYPE:
        raise TranslationError(
            "mapped Codex models only support base64 application/pdf documents; "
            f"got source type {source_type!r} with media type {media_type!r}"
        )
    data = source.get("data")
    if not isinstance(data, str) or not data:
        raise TranslationError("document source has no base64 data")
    title = block.get("title")
    filename = title if isinstance(title, str) and title else "document.pdf"
    return {
        "type": "input_file",
        "filename": filename,
        "file_data": f"data:{_SUPPORTED_DOCUMENT_MEDIA_TYPE};base64,{data}",
    }


def _collect_run_call_signatures(
    messages: list[Any], start: int, custom_provider: str,
) -> tuple[int, dict[tuple[int, int], str]]:
    """Validate the entire run before associating signatures with original coordinates."""
    carrier_counts: dict[str, int] = {}
    tool_use_coordinates: dict[str, list[tuple[int, int]]] = {}
    matching_signatures: dict[str, str] = {}
    end = start
    while end < len(messages):
        message = messages[end]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            break
        content = message.get("content")
        if isinstance(content, list):
            for block_index, block in enumerate(content):
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    call_id = block.get("id")
                    if isinstance(call_id, str):
                        tool_use_coordinates.setdefault(call_id, []).append((end, block_index))
                elif block.get("type") == "thinking":
                    carrier = decode_call_signature_carrier(block.get("signature"))
                    if carrier is None:
                        continue
                    carrier_counts[carrier.call_id] = carrier_counts.get(carrier.call_id, 0) + 1
                    if carrier.provider == custom_provider:
                        matching_signatures[carrier.call_id] = carrier.signature
        end += 1

    return end, {
        tool_use_coordinates[call_id][0]: signature
        for call_id, signature in matching_signatures.items()
        if carrier_counts[call_id] == 1 and len(tool_use_coordinates.get(call_id, [])) == 1
    }


def _translate_messages(
    claude_request: dict[str, Any],
    name_map: dict[str, str],
    *,
    custom_provider: str | None,
    tool_state: ToolState,
) -> list[dict[str, Any]]:
    input_items: list[dict[str, Any]] = []

    system_message = _translate_system_prompt(claude_request.get("system"))
    if system_message is not None:
        input_items.append(system_message)

    messages = claude_request.get("messages") or []
    run_end = 0
    call_signatures: dict[tuple[int, int], str] = {}
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        role = message.get("role", "")
        content = message.get("content")
        if role == "assistant" and custom_provider is not None and message_index >= run_end:
            run_end, call_signatures = _collect_run_call_signatures(
                messages, message_index, custom_provider,
            )

        if role == "system":
            # Control events remain chronological developer records; callable
            # schemas come from the final active set, not historical references.
            parts = []
            if isinstance(content, str):
                parts.append({"type": "input_text", "text": content})
            elif isinstance(content, list):
                for block_index, block in enumerate(content):
                    if not isinstance(block, dict):
                        continue
                    marker = tool_state.markers.get((message_index, block_index))
                    if marker is not None:
                        parts.append({"type": "input_text", "text": marker})
                    elif block.get("type") == "text":
                        parts.append({"type": "input_text", "text": block.get("text", "")})
            if parts:
                input_items.append({"type": "message", "role": "developer", "content": parts})
            continue

        content_parts: list[dict[str, Any]] = []

        def flush(parts: list[dict[str, Any]] = content_parts, message_role: str = role) -> None:
            if parts:
                input_items.append(
                    {"type": "message", "role": message_role, "content": list(parts)}
                )
                parts.clear()

        text_part_type = "output_text" if role == "assistant" else "input_text"

        if isinstance(content, str):
            content_parts.append({"type": text_part_type, "text": content})
            flush()
            continue
        if not isinstance(content, list):
            continue

        for block_index, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")

            if block_type == "text":
                content_parts.append({"type": text_part_type, "text": block.get("text", "")})
            elif block_type == "document":
                content_parts.append(_translate_document_block(block, role))
            elif block_type == "image":
                image_url = _image_url(block.get("source") or {})
                if image_url:
                    content_parts.append({"type": "input_image", "image_url": image_url})
            elif block_type == "thinking":
                if role != "assistant":
                    continue
                signature = block.get("signature") or ""
                if is_call_signature_carrier(signature):
                    continue
                if not is_gpt_reasoning_signature(signature):
                    continue
                flush()
                input_items.append(
                    {
                        "type": "reasoning",
                        "summary": [],
                        "content": None,
                        "encrypted_content": signature,
                    }
                )
            elif block_type == "tool_use":
                flush()
                name = block.get("name", "")
                tool_use_id = block.get("id", "")
                function_call: dict[str, Any] = {
                    "type": "function_call",
                    "call_id": shorten_call_id(tool_use_id),
                    "name": name_map.get(name, shorten_tool_name(name)),
                    "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                }
                signature = call_signatures.get((message_index, block_index))
                if signature is not None:
                    function_call["extra_content"] = {
                        "google": {"thought_signature": signature}
                    }
                input_items.append(function_call)
            elif block_type == "tool_result":
                flush()
                result_content = block.get("content")
                if isinstance(result_content, list):
                    result_content = [
                        {"type": "text", "text": tool_state.references[(message_index, block_index, index)]}
                        if (message_index, block_index, index) in tool_state.references else item
                        for index, item in enumerate(result_content)
                    ]
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": shorten_call_id(block.get("tool_use_id", "")),
                        "output": _translate_tool_result_output(
                            result_content, is_error=block.get("is_error") is True
                        ),
                    }
                )
        flush()

    return input_items



def web_search_tool_names(claude_request: dict[str, Any]) -> set[str]:
    return {
        tool["name"]
        for tool in claude_request.get("tools") or []
        if isinstance(tool, dict)
        and tool.get("type") in _CLAUDE_WEB_SEARCH_TOOL_TYPES
        and tool.get("name")
    }


def _translate_web_search_tool(tool: dict[str, Any]) -> dict[str, Any]:
    web_search_tool: dict[str, Any] = {"type": "web_search"}
    allowed_domains = tool.get("allowed_domains")
    if isinstance(allowed_domains, list) and allowed_domains:
        web_search_tool["filters"] = {"allowed_domains": allowed_domains}
    user_location = tool.get("user_location")
    if isinstance(user_location, dict) and user_location:
        web_search_tool["user_location"] = user_location
    return web_search_tool


def _translate_tools(
    claude_request: dict[str, Any],
    name_map: dict[str, str],
    *,
    codex_regex_compat: bool = False,
    tool_state: ToolState,
) -> list[dict[str, Any]] | None:
    tools = tool_state.tools
    if not isinstance(tools, list):
        return None

    translated: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") in _CLAUDE_WEB_SEARCH_TOOL_TYPES:
            translated.append(_translate_web_search_tool(tool))
            continue
        name = tool.get("name", "")
        function_tool: dict[str, Any] = {
            "type": "function",
            "name": name_map.get(name, shorten_tool_name(name)),
            "parameters": _normalize_tool_parameters(
                tool.get("input_schema"), codex_regex_compat=codex_regex_compat
            ),
            "strict": False,
        }
        if tool.get("description"):
            function_tool["description"] = tool["description"]
        if name == "ToolSearch":
            function_tool["description"] = (
                "Search the client tool catalog. Use original tool names in select: queries. "
                "Results identify original names and callable aliases. Call only currently "
                "declared functions and follow their parameter schemas. "
                + function_tool.get("description", "")
            )
        translated.append(function_tool)
    return translated


def _translate_tool_choice(
    tool_choice: Any, name_map: dict[str, str], web_search_names: set[str]
) -> Any:
    if not isinstance(tool_choice, dict):
        return "auto"
    choice_type = tool_choice.get("type", "")
    if choice_type == "any":
        return "required"
    if choice_type == "none":
        return "none"
    if choice_type == "tool":
        name = tool_choice.get("name", "")
        if not name:
            return "auto"
        if name in web_search_names:
            return {"type": "web_search"}
        return {"type": "function", "name": name_map.get(name, shorten_tool_name(name))}
    return "auto"


def _budget_to_effort(budget: int) -> str:
    for threshold, effort in _EFFORT_BUDGET_THRESHOLDS:
        if budget <= threshold:
            return effort
    return "xhigh"


def _derive_reasoning_effort(claude_request: dict[str, Any]) -> str:
    thinking = claude_request.get("thinking")
    if not isinstance(thinking, dict):
        return "medium"

    thinking_type = thinking.get("type")
    if thinking_type == "enabled":
        budget = thinking.get("budget_tokens")
        if isinstance(budget, int) and budget > 0:
            return _budget_to_effort(budget)
        return "medium"
    if thinking_type in ("adaptive", "auto"):
        output_config = claude_request.get("output_config")
        effort = output_config.get("effort") if isinstance(output_config, dict) else None
        if isinstance(effort, str) and effort.strip().lower() in (
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ):
            return effort.strip().lower()
        return "xhigh"
    if thinking_type == "disabled":
        return "low"
    return "medium"


def translate_claude_request_to_codex(
    claude_request: dict[str, Any],
    codex_model: str,
    reasoning_effort_override: str | None = None,
    *,
    service_tier: str | None = None,
    custom_provider: str | None = None,
    codex_regex_compat: bool = False,
    tool_state: ToolState | None = None,
    beta_header: str | None = None,
) -> dict[str, Any]:
    """Build a Codex Responses API payload, optionally with a service tier.

    codex_regex_compat rewrites ECMAScript property escapes (\\p{...})
    in tool
    schemas into Python re classes; it must only be enabled for routes whose
    upstream validates schemas like Python's re module (the Codex backend),
    because the rewrite rejects patterns a JavaScript engine accepts.
    """
    if tool_state is None:
        try:
            tool_state = compile_tool_state(claude_request, beta_header=beta_header)
        except ToolProtocolError as exc:
            raise TranslationError(str(exc)) from exc
    name_map = tool_state.name_map
    # Server-history normalization replaces blocks in place, preserving event
    # coordinates. Compile controls first so legal native placement is retained.
    claude_request = normalize_server_tool_history(
        claude_request, should_replay_native_search=True,
    )

    payload: dict[str, Any] = {
        "model": codex_model,
        "instructions": "",
        "input": _translate_messages(
            claude_request,
            name_map,
            custom_provider=custom_provider,
            tool_state=tool_state,
        ),
        "reasoning": {
            "effort": reasoning_effort_override or _derive_reasoning_effort(claude_request),
            "summary": "auto",
        },
        "stream": True,
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": derive_session_id(claude_request),
    }
    if service_tier is not None:
        payload["service_tier"] = service_tier

    tools = _translate_tools(
        claude_request, name_map, codex_regex_compat=codex_regex_compat, tool_state=tool_state
    )
    # An empty tools list means "no tools": neither field may go out, since
    # Grok 400s on tool_choice without tools and Codex rejects
    # parallel_tool_calls without tools.
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = _translate_tool_choice(
            claude_request.get("tool_choice"), name_map,
            {tool["name"] for tool in tool_state.tools if tool.get("type") in _CLAUDE_WEB_SEARCH_TOOL_TYPES}
        )

    # The Responses API rejects parallel_tool_calls when no tools are present.
    if tools:
        tool_choice = claude_request.get("tool_choice")
        disable_parallel = isinstance(tool_choice, dict) and bool(
            tool_choice.get("disable_parallel_tool_use")
        )
        payload["parallel_tool_calls"] = not disable_parallel

    return payload
