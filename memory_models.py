"""Memory records shared by storage and extraction, independent of an LLM SDK."""

from dataclasses import dataclass
from datetime import date, datetime
import math
import re
from typing import Literal, Protocol


MAX_MEMORY_CONTENT = 1000
MAX_CLAIM_KEY = 160
MAX_SOURCES = 16
MAX_SOURCE_QUOTE = 2000
INFERENCE_CONFIDENCE_CAP = 0.5


def _bounded_text(value, name, maximum):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{name} 必须为非空且长度有限的字符串。")
    if "\x00" in value:
        raise ValueError(f"{name} 不允许包含空字符。")


def validate_event_time(value):
    """Allow a known ISO calendar date or timestamp, without inventing precision."""
    if value is None:
        return
    if not isinstance(value, str) or len(value) > 40:
        raise ValueError("event_time 必须为 ISO 日期、时间或 null。")
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            date.fromisoformat(value)
        elif re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?"
            r"(?:Z|[+-]\d{2}:\d{2})", value
        ):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.utcoffset() is None:
                raise ValueError
        else:
            raise ValueError
    except ValueError:
        raise ValueError("event_time 必须为有效的 ISO 日期或时间。") from None


@dataclass(frozen=True)
class MemoryCandidate:
    content: str
    memory_type: Literal["semantic", "episodic"]
    subject: Literal["user", "agent", "other"]
    claim_key: str
    evidence_kind: Literal["statement", "observation", "inference"]
    confidence: float
    importance: float
    source_message_ids: tuple[int, ...]
    source_quotes: tuple[str, ...]
    event_time: str | None = None
    supersedes_id: int | None = None

    def __post_init__(self):
        _bounded_text(self.content, "content", MAX_MEMORY_CONTENT)
        _bounded_text(self.claim_key, "claim_key", MAX_CLAIM_KEY)
        if self.memory_type not in ("semantic", "episodic"):
            raise ValueError("memory_type 必须为 semantic 或 episodic。")
        if self.subject not in ("user", "agent", "other"):
            raise ValueError("subject 必须为 user、agent 或 other。")
        if self.evidence_kind not in ("statement", "observation", "inference"):
            raise ValueError("evidence_kind 不合法。")
        for name in ("confidence", "importance"):
            value = getattr(self, name)
            if type(value) not in (int, float):
                raise ValueError(f"{name} 必须为有限数值。")
            if not 0 <= value <= 1 or not math.isfinite(value):
                raise ValueError(f"{name} 必须位于 0 到 1。")
        if self.evidence_kind == "inference" and self.confidence > INFERENCE_CONFIDENCE_CAP:
            raise ValueError("推测记忆的 confidence 不得超过 0.5。")
        if not isinstance(self.source_message_ids, tuple) or not isinstance(self.source_quotes, tuple):
            raise ValueError("来源 ID 与原文引用必须为 tuple。")
        if len(self.source_message_ids) != len(self.source_quotes):
            raise ValueError("来源 ID 与原文引用必须一一对应。")
        if len(self.source_message_ids) > MAX_SOURCES:
            raise ValueError("来源条数超出限制。")
        if any(type(value) is not int or value < 1 for value in self.source_message_ids):
            raise ValueError("来源消息 ID 必须为正整数。")
        if len(set(self.source_message_ids)) != len(self.source_message_ids):
            raise ValueError("来源消息 ID 不得重复。")
        for quote in self.source_quotes:
            _bounded_text(quote, "source_quote", MAX_SOURCE_QUOTE)
        if self.supersedes_id is not None and (
            type(self.supersedes_id) is not int or self.supersedes_id < 1
        ):
            raise ValueError("supersedes_id 必须为正整数或 null。")
        validate_event_time(self.event_time)


class MemoryExtractor(Protocol):
    """Replace this adapter to use another model or a deterministic extractor."""

    def extract(self, messages: list[dict], existing: list[dict]) -> list[MemoryCandidate]:
        ...
