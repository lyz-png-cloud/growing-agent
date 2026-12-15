"""Strict audit conclusions; no private reasoning, SDK, or database access."""

import math
import re
from typing import Protocol


class ReflectionError(ValueError):
    """Safe public error without provider data or private source text."""


class ReflectionEngine(Protocol):
    def reflect(self, messages: list[dict], memories: list[dict],
                self_state: list[dict]) -> dict: ...


def _text(value, maximum=800):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum or "\x00" in value:
        raise ReflectionError("反思文本无效或超出预算。")


def _ids(values, allowed):
    if not isinstance(values, list) or len(values) > 16 or len(set(map(str, values))) != len(values):
        raise ReflectionError("反思来源列表无效。")
    if any(type(item) is not int or item < 1 or item not in allowed for item in values):
        raise ReflectionError("反思引用了未提供的来源。")


def validate_reflection_result(payload, messages, memories, existing_self=(), *, fact_prefix_resolver=None):
    """Reject the entire batch on malformed/fabricated provenance.

    Quotes prove that an utterance occurred, never that its assertion is true.
    Semantic admission of a proposed self hypothesis is a separate local policy.
    """
    if not isinstance(messages, list) or not 0 < len(messages) <= 16:
        raise ReflectionError("反思经历批次无效。")
    source_map = {}
    for item in messages:
        if (not isinstance(item, dict) or type(item.get("id")) is not int
                or item["id"] in source_map or item.get("role") not in {"user", "assistant"}
                or not isinstance(item.get("content"), str)):
            raise ReflectionError("反思来源无效。")
        source_map[item["id"]] = item
    memory_map = {item["id"]: item for item in memories
                  if isinstance(item, dict) and type(item.get("id")) is int
                  and item.get("status") == "active"}
    if not isinstance(payload, dict) or set(payload) != {
        "kind", "facts", "inferences", "uncertainties", "proposals"
    } or payload["kind"] not in {"experience", "metacognitive", "self"}:
        raise ReflectionError("反思顶层结构无效。")
    total = 0
    for bucket in ("facts", "inferences", "uncertainties"):
        claims = payload[bucket]
        if not isinstance(claims, list) or len(claims) > 6:
            raise ReflectionError("反思结论数量超限。")
        total += len(claims)
        for claim in claims:
            if not isinstance(claim, dict) or set(claim) != {
                "text", "source_message_ids", "source_quotes", "memory_ids"
            }:
                raise ReflectionError("反思结论字段无效。")
            _text(claim["text"])
            _ids(claim["source_message_ids"], source_map)
            _ids(claim["memory_ids"], memory_map)
            quotes = claim["source_quotes"]
            if (not claim["source_message_ids"] or not isinstance(quotes, list)
                    or len(quotes) != len(claim["source_message_ids"])):
                raise ReflectionError("结论需要真实经历引用。")
            for message_id, quote in zip(claim["source_message_ids"], quotes):
                _text(quote, 1000)
                if quote not in source_map[message_id]["content"]:
                    raise ReflectionError("结论引用不是来源原文。")
                if (bucket in {"inferences", "uncertainties"}
                        and source_map[message_id]["role"] == "assistant"
                        and source_map[message_id].get("injected_growth")):
                    raise ReflectionError("受反思或自我上下文影响的输出不能成为新推断依据。")
            if bucket == "facts":
                # Only auditable utterance-level facts may enter this bucket.
                valid = False
                for message_id, quote in zip(claim["source_message_ids"], quotes):
                    prefix = (fact_prefix_resolver(source_map[message_id]) if fact_prefix_resolver is not None
                        else "用户陈述：" if source_map[message_id]["role"] == "user" else "可观察输出：")
                    if claim["text"] == prefix + quote:
                        valid = True
                if not valid:
                    raise ReflectionError("事实必须保留陈述主体并逐字引用。")
    proposals = payload["proposals"]
    if not isinstance(proposals, list) or len(proposals) > 4 or total > 12:
        raise ReflectionError("自我更新建议数量超限。")
    keys = set()
    existing_keys = {item.get("key") for item in existing_self if isinstance(item, dict)}
    for proposal in proposals:
        if not isinstance(proposal, dict) or set(proposal) != {
            "key", "category", "text", "confidence", "evidence", "counterevidence", "memory_ids", "operation"
        }:
            raise ReflectionError("自我更新建议字段无效。")
        _text(proposal["text"])
        if (not isinstance(proposal["key"], str)
                or not re.fullmatch(r"agent\.[a-z0-9_.-]{1,100}", proposal["key"])
                or proposal["key"] in keys):
            raise ReflectionError("自我更新键无效或重复。")
        keys.add(proposal["key"])
        if proposal["category"] not in {
            "preference", "interest", "judgment", "behavior", "self_knowledge", "open_question"
        } or proposal["operation"] not in {"support", "counter", "retract"}:
            raise ReflectionError("自我更新类型无效。")
        confidence = proposal["confidence"]
        if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ReflectionError("自我更新可信度无效。")
        _ids(proposal["memory_ids"], memory_map)
        if proposal["operation"] != "support" and proposal["key"] not in existing_keys:
            raise ReflectionError("不能撤销未提供的自我认识。")
        for field in ("evidence", "counterevidence"):
            records = proposal[field]
            if not isinstance(records, list) or len(records) > 16:
                raise ReflectionError("自我更新证据列表无效。")
            used = set()
            for record in records:
                if not isinstance(record, dict) or set(record) != {"message_id", "quote"}:
                    raise ReflectionError("自我更新证据字段无效。")
                _ids([record["message_id"]], source_map)
                _text(record["quote"], 1000)
                if record["message_id"] in used or record["quote"] not in source_map[record["message_id"]]["content"]:
                    raise ReflectionError("自我更新证据重复或不属于原文。")
                used.add(record["message_id"])
        if proposal["operation"] == "support":
            if not proposal["evidence"] or not any(
                source_map[e["message_id"]]["role"] == "assistant" for e in proposal["evidence"]
            ):
                raise ReflectionError("用户偏好或陈述不能直接成为 Agent 的自我认识。")
        elif not proposal["counterevidence"]:
            raise ReflectionError("撤销或反例更新需要真实反例。")
    return payload
