"""Immutable, batch-local evidence IDs for the experimental reflection adapter.

Only complete input user/assistant pairs are accepted. The first selector is
deliberately full-message-only: a message longer than the existing 1000 Python
codepoint quote limit has no selectable entry. No prefix, paragraph or arbitrary
offset is advertised as semantically safe. Omissions are explicit metadata.

An ID authenticates the selected input version, not its truth, speaker intent or
semantic support. The adapter must retain full messages, the strict reflection
validator and the Store's current provenance/privacy/independent-turn checks.
This module accesses neither databases, files, credentials nor model providers.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType

from reflection_models import ReflectionError


ID_VERSION = "egra1"
WINDOW_POLICY = "full-message-only-v1"
MAX_QUOTE_CHARS = 1000


def _json_tree(value):
    """Reject implicit JSON coercions; every original field binds the version."""
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise ReflectionError("证据目录来源字段无效。")
        for item in value.values():
            _json_tree(item)
    elif type(value) is list:
        for item in value:
            _json_tree(item)
    elif type(value) is float:
        if not math.isfinite(value):
            raise ReflectionError("证据目录来源字段无效。")
    elif value is not None and type(value) not in (str, int, bool):
        raise ReflectionError("证据目录来源字段无效。")


def _canonical(value):
    try:
        _json_tree(value)
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except ReflectionError:
        raise
    except (TypeError, ValueError, OverflowError, UnicodeError, RecursionError):
        raise ReflectionError("证据目录来源字段无效。") from None


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _source_snapshot(messages):
    if (type(messages) is not list or not 0 < len(messages) <= 16
            or len(messages) % 2):
        raise ReflectionError("证据目录需要有界完整交互轮。")
    # Validate the captured value, rather than retaining/validating mutable input
    # and only serializing it later. The caller may update sources afterwards.
    snapshot = _canonical(messages)
    messages = json.loads(snapshot)
    if not 0 < len(messages) <= 16 or len(messages) % 2:
        raise ReflectionError("证据目录需要有界完整交互轮。")
    ids, positions = set(), set()
    for row in messages:
        if type(row) is not dict:
            raise ReflectionError("证据目录来源无效。")
        if any(type(row.get(key)) is not int or row[key] < 1
               for key in ("id", "conversation_id", "position")):
            raise ReflectionError("证据目录来源标识无效。")
        if (row["id"] in ids or (row["conversation_id"], row["position"]) in positions
                or type(row.get("role")) is not str or row["role"] not in {"user", "assistant"}):
            raise ReflectionError("证据目录来源重复或主体无效。")
        if (type(row.get("content")) is not str or not row["content"].strip()
                or "\x00" in row["content"]
                or type(row.get("created_at")) is not str or not row["created_at"].strip()
                or "\x00" in row["created_at"]
                or ("injected_growth" in row and type(row["injected_growth"]) is not bool)):
            raise ReflectionError("证据目录来源内容或版本无效。")
        ids.add(row["id"])
        positions.add((row["conversation_id"], row["position"]))
    for index in range(0, len(messages), 2):
        user, assistant = messages[index:index + 2]
        if (user["role"] != "user" or assistant["role"] != "assistant"
                or user["conversation_id"] != assistant["conversation_id"]
                or assistant["position"] != user["position"] + 1):
            raise ReflectionError("证据目录不能引用不完整或错位交互轮。")
    return snapshot


@dataclass(frozen=True, repr=False)
class _Entry:
    id: str
    message_id: int
    start: int
    end: int
    quote: str

    def as_dict(self):
        return {"id": self.id, "message_id": self.message_id,
                "start": self.start, "end": self.end, "quote": self.quote}


@dataclass(frozen=True, init=False, repr=False)
class EvidenceCatalogue:
    """Build an immutable catalogue from this batch's complete source snapshot.

    ``namespace`` names the isolated source/material version; it cannot be empty.
    ``spans`` optionally selects a subset as a list of dictionaries containing
    exactly ``message_id,start,end``. Only automatic full-message windows are
    accepted, without duplicate message IDs. Offsets are Python codepoints.

    ``entries`` and ``omissions`` return fresh serializable dictionaries. Mutating
    either or the caller's original input never changes the held bytes/records.
    ``resolve`` compares the entire current batch (including all JSON fields and
    ordering) before returning the existing validator's message_id/quote shape.
    Source retrieval/authorization, live privacy state and semantic admission
    remain the caller's responsibility; this catalogue performs no such lookup.
    """

    _namespace: str
    _snapshot: bytes
    _snapshot_sha256: str
    _entries: tuple
    _entry_map: object
    _omissions: tuple

    def __init__(self, messages, namespace, spans=None):
        if (type(namespace) is not str or not namespace.strip()
                or len(namespace) > 1024 or "\x00" in namespace):
            raise ReflectionError("证据目录来源命名空间无效。")
        snapshot = _source_snapshot(messages)
        # Parse our canonical bytes to sever every mutable reference to input.
        held_messages = json.loads(snapshot)
        batch_hash = _sha(_canonical({"domain": "egra1-source-snapshot",
                                     "namespace": namespace, "messages": held_messages}))
        windows, omissions = {}, []
        for row in held_messages:
            length = len(row["content"])
            if length <= MAX_QUOTE_CHARS:
                windows[row["id"]] = (0, length)
            else:
                omissions.append((row["id"], length, "full_message_over_quote_limit"))
        selected = windows
        if spans is not None:
            if type(spans) is not list or len(spans) > len(held_messages):
                raise ReflectionError("证据目录片段选择无效。")
            selected = {}
            for span in spans:
                if (type(span) is not dict or set(span) != {"message_id", "start", "end"}
                        or any(type(span[key]) is not int for key in span)):
                    raise ReflectionError("证据目录片段边界无效。")
                mid = span["message_id"]
                if (mid in selected or mid not in windows
                        or (span["start"], span["end"]) != windows[mid]):
                    raise ReflectionError("证据目录只允许安全完整消息片段。")
                selected[mid] = windows[mid]
        entries = []
        for pair_index in range(0, len(held_messages), 2):
            pair = held_messages[pair_index:pair_index + 2]
            pair_hash = _sha(_canonical(pair))
            for row in pair:
                if row["id"] not in selected:
                    continue
                start, end = selected[row["id"]]
                quote = row["content"][start:end]
                fingerprint = {
                    "domain": "egra1-evidence-entry", "version": ID_VERSION,
                    "window_policy": WINDOW_POLICY, "namespace": namespace,
                    "batch_snapshot_sha256": batch_hash,
                    "message_id": row["id"], "conversation_id": row["conversation_id"],
                    "role": row["role"], "position": row["position"],
                    "created_at": row["created_at"],
                    "message_snapshot_sha256": _sha(_canonical(row)),
                    "complete_turn_snapshot_sha256": pair_hash,
                    "start": start, "end": end, "span_sha256": _sha(quote.encode("utf-8")),
                }
                evidence_id = ID_VERSION + ":" + _sha(_canonical(fingerprint))
                entries.append(_Entry(evidence_id, row["id"], start, end, quote))
        object.__setattr__(self, "_namespace", namespace)
        object.__setattr__(self, "_snapshot", snapshot)
        object.__setattr__(self, "_snapshot_sha256", batch_hash)
        object.__setattr__(self, "_entries", tuple(entries))
        object.__setattr__(self, "_entry_map", MappingProxyType({entry.id: entry for entry in entries}))
        object.__setattr__(self, "_omissions", tuple(omissions))

    @property
    def entries(self):
        return [entry.as_dict() for entry in self._entries]

    @property
    def omissions(self):
        return [{"message_id": mid, "content_characters": length, "reason": reason}
                for mid, length, reason in self._omissions]

    @property
    def snapshot_sha256(self):
        return self._snapshot_sha256

    @property
    def namespace(self):
        return self._namespace

    @property
    def window_policy(self):
        return WINDOW_POLICY

    def resolve(self, evidence_id, messages):
        if type(evidence_id) is not str or evidence_id not in self._entry_map:
            raise ReflectionError("证据引用不是本批目录中可用的标识。")
        if _source_snapshot(messages) != self._snapshot:
            raise ReflectionError("证据来源快照已改变。")
        entry = self._entry_map[evidence_id]
        return {"message_id": entry.message_id, "quote": entry.quote}
