"""Optional metadata callbacks for the existing growth pipeline; no log storage.

Only fixed local failure codes are exposed. Provider exception text, source
text, quotes, keys/headers and raw structured responses do not belong here.
Synthetic experiment response retention is handled by the experiment harness.
"""

import copy
import hashlib
import json
import re


_LOCAL_REASONS = {
    "记忆提取 JSON 存在重复字段。": "duplicate_json_key",
    "记忆提取 JSON 含无效数值。": "nonfinite_json_number",
    "记忆提取消息批次无效或超出限制。": "input_message_limit",
    "记忆提取候选批次无效或超出限制。": "input_candidate_limit",
    "记忆提取来源消息无效。": "invalid_source_message",
    "已有记忆候选无效。": "invalid_existing_memory",
    "已有记忆候选 ID 无效。": "invalid_existing_memory_id",
    "记忆提取输入无法编码。": "input_encoding_failed",
    "记忆提取输入长度超出限制。": "input_character_budget",
    "记忆提取顶层结构无效。": "invalid_top_level",
    "记忆提取条数无效或超出限制。": "candidate_limit",
    "记忆提取字段无效。": "invalid_candidate_fields",
    "自动提取记忆必须提供来源及原文引用。": "missing_source_quotes",
    "记忆提取内容未通过校验。": "candidate_model_validation",
    "记忆提取来源或原文引用无效。": "invalid_source_quote",
    "自动提取不接受无法核实的 Agent 经历。": "unsupported_agent_experience",
    "assistant 输出不能作为直接事实陈述来源。": "invalid_statement_role",
    "assistant 输出必须保留推测标记。": "missing_inference_marker",
    "记忆取代关联无效。": "invalid_supersedes_link",
    "推测不能取代事实陈述或观察。": "inference_replaces_fact",
    "记忆提取请求失败；原聊天记录仍然保留。": "request_failed",
    "记忆提取回复未正常完成。": "response_incomplete",
    "记忆提取请求未生成结果。": "response_refusal",
    "记忆提取回复为空或过长。": "response_empty_or_over_budget",
    "记忆提取回复不是有效 JSON 结果。": "invalid_json_response",
    "反思 JSON 字段重复。": "duplicate_json_key",
    "反思 JSON 数值无效。": "nonfinite_json_number",
    "反思输入数量超限。": "input_candidate_limit",
    "反思输入不能编码。": "input_encoding_failed",
    "反思输入超出字符预算。": "input_character_budget",
    "反思请求失败。": "request_failed",
    "反思回复未完整结束。": "response_incomplete",
    "反思回复为空或超出预算。": "response_empty_or_over_budget",
    "反思回复不是有效 JSON。": "invalid_json_response",
    "反思文本无效或超出预算。": "invalid_text",
    "反思来源列表无效。": "invalid_source_list",
    "反思引用了未提供的来源。": "unprovided_source_id",
    "反思经历批次无效。": "invalid_experience_batch",
    "反思来源无效。": "invalid_source_message",
    "反思顶层结构无效。": "invalid_top_level",
    "反思结论数量超限。": "candidate_limit",
    "反思结论字段无效。": "invalid_candidate_fields",
    "结论需要真实经历引用。": "missing_source_quotes",
    "结论引用不是来源原文。": "invalid_source_quote",
    "受反思或自我上下文影响的输出不能成为新推断依据。": "influenced_source",
    "事实必须保留陈述主体并逐字引用。": "fact_attribution_or_exact_text",
    "自我更新建议数量超限。": "proposal_limit",
    "自我更新建议字段无效。": "invalid_proposal_fields",
    "自我更新键无效或重复。": "invalid_or_duplicate_proposal_key",
    "自我更新类型无效。": "invalid_proposal_type",
    "自我更新可信度无效。": "invalid_confidence",
    "不能撤销未提供的自我认识。": "unprovided_retraction_target",
    "自我更新证据列表无效。": "invalid_evidence_list",
    "自我更新证据字段无效。": "invalid_evidence_fields",
    "自我更新证据重复或不属于原文。": "duplicate_or_invalid_evidence_quote",
    "用户偏好或陈述不能直接成为 Agent 的自我认识。": "missing_assistant_behavior",
    "撤销或反例更新需要真实反例。": "missing_counterevidence",
    "反思期间原始消息已改变。": "source_snapshot_changed",
    "反思来源重复或已失效。": "source_evidence_invalidated",
    "反思期间相关记忆已经变化。": "memory_snapshot_changed",
    "反思批次混合了已经处理的经历。": "mixed_processed_batch",
    "提取期间原始消息已改变。": "source_snapshot_changed",
    "提取期间原始消息已被修改或删除，请重新读取。": "source_snapshot_changed",
    "提取批次包含重复来源消息。": "duplicate_source_message",
    "提取批次含有已处理或已禁止提取的消息。": "source_evidence_invalidated",
    "记忆引用必须是来源消息中的原文。": "invalid_source_quote",
    "记忆来源只能使用当前批次中的真实消息。": "unprovided_source_id",
    "记忆必须含有对应的来源消息和原文引用。": "missing_source_quotes",
}


def emit_diagnostic(callback, event):
    """Observer failure must not alter processing, transactions or model calls."""
    if callback is not None:
        try:
            callback(copy.deepcopy(event))
        except Exception:
            pass


def source_snapshot(messages):
    serialized = json.dumps(messages, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"))
    return {
        "source_snapshot_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        "source_message_ids": [message["id"] for message in messages],
        "source_message_count": len(messages),
        "effective_turn_count": len(messages) // 2,
    }


def exception_category(error):
    """Fixed categories, without inspecting provider message/header/body."""
    name = type(error).__name__.lower()
    if "timeout" in name:
        return "timeout"
    if "authentication" in name or "permissiondenied" in name:
        return "authentication"
    if "ratelimit" in name:
        return "rate_limit"
    if "connection" in name:
        return "connection"
    return "request_error"


def annotate_failure(error, stage, category=None, cause=None):
    """Mark a locally owned safe exception after suppressing the provider cause."""
    error.diagnostic_stage = stage
    error.diagnostic_category = category
    error.diagnostic_cause_type = type(cause).__name__ if cause is not None else None
    return error


def failure_metadata(error, stage):
    name = type(error).__name__
    safe_name = name if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,79}", name) else "Exception"
    # Lookup returns a fixed code or unknown_error; never return exception text.
    try:
        reason = _LOCAL_REASONS.get(str(error), "unknown_error")
    except Exception:
        reason = "unknown_error"
    owned = type(error).__module__ in {"memory_extraction", "reflection_models"}
    failed_stage = getattr(error, "diagnostic_stage", stage) if owned else stage
    category = getattr(error, "diagnostic_category", None) if owned else None
    cause_type = getattr(error, "diagnostic_cause_type", None) if owned else None
    if not isinstance(cause_type, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,79}", cause_type):
        cause_type = None
    category = category or {
        "input": "input_error", "parse": "parse_error", "response": "response_error",
        "validation": "validation_error", "save": "storage_error",
        "request": "request_error", "retrieval": "retrieval_error",
    }.get(failed_stage, "processing_error")
    return {
        "failed_stage": failed_stage, "reason_code": reason,
        "error_type": safe_name, "exception_category": category,
        "cause_error_type": cause_type,
        "parse_error_type": cause_type if failed_stage == "parse" else None,
        "validation_error_type": (cause_type or safe_name) if failed_stage == "validation" else None,
    }
