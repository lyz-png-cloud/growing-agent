import os
import json
import re
import copy
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv
from api_thinking import client_thinking_options
from openai import OpenAI

from conversation_store import ConversationStore
from memory_extraction import GeminiMemoryExtractor
from memory_retrieval import MemoryRetriever
from memory_retrieval import REFERENCE_RULES
from memory_service import MemoryService
from memory_store import MemoryStore, inherit_context_usage
from reflection_engine import OpenAIReflectionEngine
from reflection_service import ReflectionService
from conversation_recall import (ConversationRecall, route_query, record_recall_usage,
                                 observe_evidence)


project_dir = Path(__file__).resolve().parent
DEFAULT_DB_PATH = project_dir / "data" / "agent.db"
RUNTIME_CAPABILITIES = (
    "运行能力：本程序会持久保存完整对话，可检索有效长期记忆及有界历史会话。"
    "仅能回忆本次实际提供的证据；缺失或已删除时说明未找到。"
    "不要声称程序完全没有跨会话记忆，也不要把运行能力当作个人经历或人格。\n"
)


class IncompleteReplyError(ValueError):
    """流未正常完成或没有文本回复，本轮不能保存。"""


def get_context_limit():
    """上下文上限包含本轮用户输入，默认最多 30 条消息。"""
    try:
        limit = int(os.getenv("MAX_CONTEXT_MESSAGES", "30"))
    except ValueError:
        raise ValueError("MAX_CONTEXT_MESSAGES 必须是正整数。") from None
    if limit < 1:
        raise ValueError("MAX_CONTEXT_MESSAGES 必须是正整数。")
    return limit


def get_memory_config():
    enabled = os.getenv("MEMORY_ENABLED", "true").strip().lower()
    if enabled not in {"true", "false", "1", "0"}:
        raise ValueError("MEMORY_ENABLED 必须为 true 或 false。")
    try:
        auto_turns = int(os.getenv("MEMORY_AUTO_TURNS", "8"))
        timeout = float(os.getenv("MEMORY_TIMEOUT_SECONDS", "20"))
        max_memories = int(os.getenv("MEMORY_MAX_MEMORIES", "5"))
        max_chars = int(os.getenv("MEMORY_MAX_CONTEXT_CHARS", "3200"))
    except ValueError:
        raise ValueError("记忆配置中的数量或超时无效。") from None
    if not (1 <= auto_turns <= 100 and 0 < timeout <= 60
            and 1 <= max_memories <= 10 and 500 <= max_chars <= 10000):
        raise ValueError("记忆配置超出允许范围，请查看 README。")
    diagnostic = os.getenv("MEMORY_DIAGNOSTICS", "false").strip().lower()
    if diagnostic not in {"true", "false", "1", "0"}:
        raise ValueError("MEMORY_DIAGNOSTICS 必须为 true 或 false。")
    return dict(enabled=enabled in {"true", "1"}, diagnostics=diagnostic in {"true", "1"}, auto_turns=auto_turns,
                timeout=timeout, max_memories=max_memories, max_chars=max_chars)


def get_reflection_config():
    mode = os.getenv("REFLECTION_MODE", "manual").strip().lower()
    evidence_mode = os.getenv("SELF_MODEL_EVIDENCE_MODE", "legacy").strip().lower()
    if evidence_mode not in {"legacy", "shadow", "structured"}:
        raise ValueError("SELF_MODEL_EVIDENCE_MODE 必须为 legacy/shadow/structured。")
    flags = {}
    for variable, field in (("SELF_MODEL_BEHAVIOR_ENABLED", "behavior_enabled"),
                            ("REFLECTION_CONTEXT_ENABLED", "reflection_context_enabled")):
        value = os.getenv(variable, "false").strip().lower()
        if value not in {"true", "false", "1", "0"}:
            raise ValueError(f"{variable} 必须为 true 或 false。")
        flags[field] = value in {"true", "1"}
    try:
        auto_turns = int(os.getenv("REFLECTION_AUTO_TURNS", "8"))
        timeout = float(os.getenv("REFLECTION_TIMEOUT_SECONDS", "20"))
        max_chars = int(os.getenv("REFLECTION_MAX_CONTEXT_CHARS", "2400"))
    except ValueError:
        raise ValueError("反思配置中的数量或超时无效。") from None
    import math
    if (mode not in {"off", "manual", "auto"} or not 1 <= auto_turns <= 100
            or not math.isfinite(timeout) or not 0 < timeout <= 60
            or not 500 <= max_chars <= 10000):
        raise ValueError("反思配置超出允许范围，请查看 README。")
    return dict(mode=mode, evidence_mode=evidence_mode, auto_turns=auto_turns, timeout=timeout,
                max_context_chars=max_chars, **flags)


def filter_growth_memory_context(connection, context, include_self=False, include_reflections=False):
    """Preserve experimental isolation across growth-derived long-term memory."""
    if not context:
        return None
    import json
    from growth_store import growth_memory_claim_ids, _claim_usable
    if not context.startswith(REFERENCE_RULES):
        raise ValueError("无效的长期记忆上下文。")
    references = json.loads(context[len(REFERENCE_RULES):])["memory_references"]
    allowed = []
    for reference in references:
        usable = True
        for claim_id in growth_memory_claim_ids(connection, [reference["id"]]):
            section = connection.execute("SELECT section FROM growth_claims WHERE id=?", (claim_id,)).fetchone()[0]
            enabled = include_self if section == "proposals" else include_reflections
            if not enabled or not _claim_usable(connection, claim_id):
                usable = False
                break
        if usable:
            allowed.append(reference)
    if not allowed:
        return None
    if len(allowed) == len(references):
        return context
    return REFERENCE_RULES + json.dumps({"memory_references": allowed}, ensure_ascii=False,
                                       separators=(",", ":"))


def send_turn(
    client,
    model,
    store,
    conversation_id,
    user_input,
    max_context_messages=30,
    on_text=None,
    memory_service=None,
    reflection_service=None,
    diagnostics=None,
):
    """读取有限上下文、接收完整流，再原子保存这一轮双方消息。"""
    if not isinstance(max_context_messages, int) or max_context_messages < 1:
        raise ValueError("max_context_messages 必须是正整数。")

    include_self = bool(reflection_service and reflection_service.mode != "off"
                        and reflection_service.behavior_enabled)
    include_reflections = bool(reflection_service and reflection_service.mode != "off"
                               and reflection_service.reflection_context_enabled)

    try:
        history_records = store.load_context_records(
            conversation_id, limit=max_context_messages - 1)
    except Exception:
        # A disabled/failed memory extractor must not reintroduce forgotten data.
        # If filtering itself fails, continue with only this turn's user input.
        history_records = []
    try:
        from growth_store import filter_growth_history
        history_records = filter_growth_history(
            store._connection, history_records,
            include_self=include_self, include_reflections=include_reflections)
    except Exception:
        history_records = []
    history = [{"role": record["role"], "content": record["content"]}
               for record in history_records]
    history_ids = [record["id"] for record in history_records]
    # 截取历史可能从一条 AI 回复开始，去掉它以保留完整的历史轮次。
    if history and history[0]["role"] == "assistant":
        history = history[1:]
        history_ids = history_ids[1:]
    current_messages = history + [{"role": "user", "content": user_input}]
    injected_context = None
    injected_growth = None
    recall_records = []
    trace = {"retrieval_triggered": memory_service is not None,
             "strategy": "disabled", "retrieved_ids": [], "injected_ids": [],
             "retrieved_message_ids": [], "injected_message_ids": [],
             "session_ids": [], "status": "prepared",
             "growth_retrieval": {"status": "disabled", "retrieved_ids": [],
                 "selected_ids": [], "formatted_ids": [], "exclusions": []}}

    def emit_trace():
        if diagnostics is not None:
            # Optional telemetry must never change transaction/API behavior.
            try:
                categories = {}
                memory = trace.get("memory_retrieval", {})
                categories["memory"] = {
                    "retrieved_ids": memory.get("candidate_ids", trace["retrieved_ids"]),
                    "selected_ids": memory.get("selected_ids", trace["retrieved_ids"]),
                    "injected_ids": trace["injected_ids"],
                    "exclusions": memory.get("exclusions", []) + trace.get("memory_exclusions", [])}
                categories["history"] = {
                    "retrieved_ids": trace["retrieved_message_ids"],
                    "selected_ids": trace.get("selected_message_ids", trace["injected_message_ids"]),
                    "injected_ids": trace["injected_message_ids"],
                    "exclusions": [{"reason": trace[key]} for key in
                        ("recall_omitted", "context_omitted") if key in trace]}
                growth = trace["growth_retrieval"]
                kinds = growth.get("retrieved_by_kind", {})
                for kind in ("reflection", "self"):
                    retrieved = kinds.get(kind, [])
                    categories[kind] = {"retrieved_ids": retrieved,
                        "selected_ids": [i for i in growth.get("selected_ids", []) if i in retrieved],
                        "injected_ids": [i for i in growth.get("injected_ids", []) if i in retrieved],
                        "exclusions": [e for e in growth.get("exclusions", []) if e.get("kind") == kind]}
                categories["self"]["raw_state_counts"] = growth.get("raw_state_counts")
                categories["self"]["effective_active_count"] = growth.get("effective_active_count")
                for kind, detail in categories.items():
                    prepared = list(detail["injected_ids"])
                    detail["prepared_ids"] = prepared
                    detail["prepared_count"] = len(prepared)
                    detail["delivery_status"] = ("request_returned" if trace.get("request_sent") else
                        "unknown_request_failed" if trace["status"] == "request_failed" else "prepared_only")
                    if not trace.get("request_sent"):
                        detail["injected_ids"] = []
                    detail.update({name.replace("_ids", "_count"): len(detail[name])
                                   for name in ("retrieved_ids", "selected_ids", "injected_ids")})
                    if prepared:
                        detail["status"] = "actual_injection_success" if trace.get("request_sent") else "context_prepared"
                        if trace["status"] == "request_failed":
                            detail["injected_count"] = None
                    elif ((kind == "memory" and trace.get("retrieval_error"))
                          or (kind == "history" and trace.get("recall_error"))):
                        detail["status"] = "retrieval_exception"
                    elif kind in {"self", "reflection"} and growth.get("status") == "retrieval_failed":
                        detail["status"] = "retrieval_exception"
                    elif any(e.get("reason") in {"candidate_evidence_invalid", "evidence_invalid", "candidate_invalid"}
                             for e in detail["exclusions"]):
                        detail["status"] = "candidate_invalid"
                    elif any(e.get("reason") == "behavior_method_not_matched" for e in detail["exclusions"]):
                        detail["status"] = "method_mismatch"
                    elif detail["selected_ids"]:
                        reasons = {e.get("reason") for e in detail["exclusions"]}
                        detail["status"] = ("candidate_invalid" if "evidence_invalid" in reasons
                            else "selected_but_budget_insufficient" if reasons.intersection({
                                "context_budget", "capability_context_budget", "item_budget", "message_limit",
                                "growth_character_budget"})
                            else "selected_not_injected")
                    elif detail["retrieved_ids"]:
                        detail["status"] = ("candidate_invalid" if detail["exclusions"] and all(
                            e.get("reason") == "candidate_invalid" for e in detail["exclusions"])
                            else "active_not_selected" if kind == "self" else "candidate_not_selected")
                    else:
                        if kind in {"self", "reflection"} and growth.get("status") == "message_limit":
                            detail["status"] = "message_limit"
                        elif kind == "self" and not include_self and growth.get("effective_active_count", 0):
                            detail["status"] = "active_not_selected"
                            detail["exclusions"].append({"reason": "self_behavior_disabled"})
                        elif (kind in {"memory", "history"} and memory_service is None
                              or kind == "self" and not include_self or kind == "reflection" and not include_reflections):
                            detail["status"] = "disabled"
                        elif kind == "self" and growth.get("raw_active_count", 0) and growth.get("active_count_after_existing_reconcile") == 0:
                            detail["status"] = "candidate_invalid"
                        elif kind == "self" and (growth.get("raw_state_counts") or {}).get("hypothesis", 0):
                            detail["status"] = "no_active_candidates"
                        else:
                            detail["status"] = "no_candidates"
                trace["context_injection"] = {"categories": categories,
                    "semantic_effect": "requires_review", "request_status": trace["status"]}
                diagnostics(copy.deepcopy(trace))
            except Exception:
                pass

    if memory_service is not None:
        route, interval = route_query(user_input, history)
        trace["strategy"] = route
        reference_parts = []
        try:
            memory_context = None
            if route in {"lexical", "lexical_followup"}:
                memory_context = memory_service.context_for(user_input, history, trace=trace)
            elif route == "date":
                memory_context = memory_service.temporal_context_for(interval, trace=trace)
            before_filter_ids = ([r["id"] for r in json.loads(
                memory_context[len(REFERENCE_RULES):])["memory_references"]] if memory_context else [])
            memory_context = filter_growth_memory_context(
                store._connection, memory_context, include_self, include_reflections)
            after_filter_ids = ([r["id"] for r in json.loads(
                memory_context[len(REFERENCE_RULES):])["memory_references"]] if memory_context else [])
            trace.setdefault("memory_exclusions", []).extend({"id": i, "reason": "evidence_invalid"}
                for i in before_filter_ids if i not in after_filter_ids)
        except Exception as error:
            trace["retrieval_error"] = type(error).__name__
            memory_context = None
        if memory_context:
            # The configured memory budget includes program capability text.
            references = json.loads(memory_context[len(REFERENCE_RULES):])["memory_references"]
            formatted_ids = [r["id"] for r in references]
            budget = getattr(memory_service.retriever, "max_chars", len(memory_context) + len(RUNTIME_CAPABILITIES) + 1)
            while references and len(memory_context) + len(RUNTIME_CAPABILITIES) + 1 > budget:
                references.pop()
                memory_context = REFERENCE_RULES + json.dumps({"memory_references": references},
                    ensure_ascii=False, separators=(",", ":")) if references else None
            trace.setdefault("memory_exclusions", []).extend(
                {"id": i, "reason": "capability_context_budget"} for i in formatted_ids
                if i not in [r["id"] for r in references])
        if memory_context:
            trace["injected_ids"] = [r["id"] for r in json.loads(
                memory_context[len(REFERENCE_RULES):])["memory_references"]]
            reference_parts.append(memory_context)
        if memory_context or route in {"previous_session", "date", "invalid_date"} or re.search(
                r"try again|再试|重新试|memory|remember|recall|previous|session|conversation|记忆|回忆|记得|上次|之前|"
                r"(?:你|自身|自己的|个人).{0,15}(?:经历|成长|爱好|情绪|性格)",
                user_input, re.IGNORECASE):
            reference_parts.insert(0, RUNTIME_CAPABILITIES)
        if route in {"previous_session", "date", "invalid_date"}:
            try:
                budget = memory_service.retriever.max_chars - sum(map(len, reference_parts)) - 2
                recall, recall_records, recall_trace = ConversationRecall(
                    store._connection, max_chars=max(200, budget)).retrieve(
                        route, conversation_id, interval, include_self, include_reflections)
                trace.update(recall_trace)
                trace["selected_message_ids"] = list(trace["injected_message_ids"])
                if len(recall) <= budget:
                    reference_parts.append(recall)
                else:
                    recall_records = []
                    trace["injected_message_ids"] = []
                    trace["recall_omitted"] = "context_budget"
            except Exception as error:
                trace["recall_error"] = type(error).__name__
                recall_records = []
        if reference_parts and max_context_messages >= 2:
            # Preserve the original total message-count limit, including the
            # optional reference message. Drop whole old turns when necessary.
            while len(current_messages) + 1 > max_context_messages:
                current_messages.pop(0)
                history_ids.pop(0)
                if current_messages[0]["role"] == "assistant":
                    current_messages.pop(0)
                    history_ids.pop(0)
            current_messages.insert(0, {"role": "system", "content": "\n".join(reference_parts)})
            injected_context = memory_context
        elif max_context_messages < 2:
            trace.setdefault("memory_exclusions", []).extend(
                {"id": i, "reason": "message_limit"} for i in trace["injected_ids"])
            trace["injected_ids"] = []
            trace["injected_message_ids"] = []
            trace["context_omitted"] = "message_limit"
            recall_records = []

    if reflection_service is not None and max_context_messages >= 2:
        try:
            if diagnostics is not None and isinstance(reflection_service, ReflectionService):
                growth_context = reflection_service.context_for(user_input, history, trace=trace["growth_retrieval"])
            else:
                growth_context = reflection_service.context_for(user_input, history)
        except Exception as error:
            trace["growth_retrieval"].update(status="retrieval_failed", error_type=type(error).__name__)
            growth_context = None
        if growth_context:
            # Merge bounded references into one system slot so legacy count caps hold.
            if current_messages[0]["role"] == "system":
                current_messages[0]["content"] += "\n" + growth_context
            else:
                while len(current_messages) + 1 > max_context_messages:
                    current_messages.pop(0)
                    history_ids.pop(0)
                    if current_messages[0]["role"] == "assistant":
                        current_messages.pop(0)
                        history_ids.pop(0)
                current_messages.insert(0, {"role": "system", "content": growth_context})
            injected_growth = growth_context
            if diagnostics is not None:
                try:
                    refs = json.loads(growth_context.split("\n", 1)[1])["growth_references"]
                    trace["growth_retrieval"]["injected_ids"] = [r["id"] for r in refs]
                    trace["growth_retrieval"].setdefault("retrieved_by_kind", {
                        kind: [r["id"] for r in refs if r.get("kind") == kind] for kind in ("self", "reflection")})
                except Exception:
                    trace["growth_retrieval"]["diagnostic_status"] = "unavailable"
    elif reflection_service is not None and max_context_messages < 2:
        trace["growth_retrieval"].update(status="message_limit", exclusions=[
            {"kind": kind, "reason": "message_limit"} for kind in ("self", "reflection")])

    emit_trace()
    try:
        stream = client.chat.completions.create(
            model=model, messages=current_messages, stream=True,
            **client_thinking_options(client, model))
    except Exception as error:
        trace.update(status="request_failed", request_error_type=type(error).__name__)
        emit_trace()
        raise
    trace.update(status="request_returned", request_sent=True)
    emit_trace()
    reply_parts = []
    finish_reason = None

    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            if getattr(choice, "index", 0) != 0:
                continue
            content = getattr(choice.delta, "content", None)
            if isinstance(content, str) and content:
                reply_parts.append(content)
                if on_text is not None:
                    on_text(content)

            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
    except BaseException as error:
        trace.update(status="stream_failed", failed_stage="stream", error_type=type(error).__name__)
        emit_trace()
        raise
    finally:
        # 包括请求中断、Ctrl+C 和输出失败，均释放连接且不会写入半轮消息。
        try:
            stream.close()
        except BaseException as error:
            trace.update(status="stream_close_failed", failed_stage="stream_close", error_type=type(error).__name__)
            emit_trace()
            raise

    assistant_reply = "".join(reply_parts)
    if finish_reason != "stop":
        trace.update(status="response_incomplete", failed_stage="response", reason_code="nonstop_finish")
        emit_trace()
        raise IncompleteReplyError("未收到正常结束标记，本轮不会保存。")
    if not assistant_reply.strip():
        trace.update(status="response_incomplete", failed_stage="response", reason_code="empty_response")
        emit_trace()
        raise IncompleteReplyError("未收到有效文本回复，本轮不会保存。")

    if injected_context or injected_growth or history_ids or recall_records:
        def record_references(connection):
            if injected_context:
                memory_service.record_context_usage(connection, conversation_id, injected_context)
            inherit_context_usage(connection, conversation_id, history_ids)
            if recall_records:
                record_recall_usage(connection, conversation_id, recall_records,
                                    include_self, include_reflections)
            from growth_store import inherit_growth_context_usage
            if injected_growth:
                reflection_service.record_context_usage(connection, conversation_id, injected_growth,
                                                        history_ids=history_ids)
            else:
                inherit_growth_context_usage(connection, conversation_id, history_ids)

        try:
            store.save_turn(conversation_id, user_input, assistant_reply, on_saved=record_references)
        except Exception as error:
            trace.update(status="save_failed", failed_stage="save", error_type=type(error).__name__)
            emit_trace()
            raise
    else:
        try:
            store.save_turn(conversation_id, user_input, assistant_reply)
        except Exception as error:
            trace.update(status="save_failed", failed_stage="save", error_type=type(error).__name__)
            emit_trace()
            raise
    trace.update(status="committed", **observe_evidence(assistant_reply, bool(
        trace["injected_ids"] or trace["injected_message_ids"])))
    emit_trace()
    return assistant_reply


HELP = """命令：
/exit                  退出
/reset 或 /new         新会话，保留历史和长期记忆
/memories              列出有效记忆（最多 50 条）
/memories --all [页码]  包含失效/被取代记忆，页码从 1 开始
/memories ID           查看来源、事件时间和关联
/remember 内容         手动保存用户的语义记忆（无需 API）
/correct ID 新内容     修正记忆，保留版本关联，停止使用旧证据
/forget ID             使记忆失效并屏蔽旧证据
/forget ID --purge     物理清除当前库中的关联版本、来源完整轮及索引
                       此操作可能清除同轮的其他记忆；已有备份/第三方副本需另行处理
/consolidate           提取最早一批未处理完整对话（最多 8 轮）
/reflect               手动反思最早一批尚未处理的真实经历
/self                  查看当前自我认识及证据
/self --versions       查看自我模型版本
/self --diff A B       比较两个版本
/self --rollback ID    回滚到版本 ID，生成新版本并检查证据
/self --retract KEY    撤销一项自我认识
/self --correct KEY 内容  管理修正，保留为待证实假设
/growth                查看可追溯成长记录
/reflections [ID]      查看历史反思或完整证据
/help                  显示帮助"""


def show_consolidation_result(result):
    if result["status"] == "completed":
        print(f"[记忆提取完成：处理 {result['processed_messages']} 条消息；"
              "使用 /memories 查看结果]")
    elif result["status"] == "empty":
        print("[没有待提取的完整对话]")
    elif result["status"] == "failed":
        print(f"[记忆提取失败: {result['error_type']}；聊天已保存，待处理消息保留]")


def handle_memory_command(user_input, memory_service):
    """Handle local commands without sending them or their output to the LLM."""
    parts = user_input.split(maxsplit=1)
    command = parts[0].lower()
    known = {"/help", "/memories", "/remember", "/correct", "/forget", "/consolidate"}
    if command not in known:
        return False
    if command == "/help":
        print(HELP)
        return True
    if memory_service is None:
        print("[记忆系统未启用，请检查配置或启动时的错误类型]")
        return True
    argument = parts[1].strip() if len(parts) > 1 else ""
    memory_store = memory_service.store
    try:
        if command == "/memories":
            if argument and not argument.startswith("--all"):
                memory = memory_store.get_memory(int(argument))
                if memory is None:
                    print("[未找到该记忆]")
                else:
                    import json
                    print(json.dumps(memory, ensure_ascii=False, indent=2))
            else:
                page = 1
                if argument:
                    flags = argument.split()
                    if flags[0] != "--all" or len(flags) > 2:
                        raise ValueError("参数无效")
                    page = int(flags[1]) if len(flags) == 2 else 1
                    if page < 1:
                        raise ValueError("页码无效")
                memories = memory_store.list_memories(
                    limit=50, offset=(page - 1) * 50, include_inactive=bool(argument))
                for memory in memories:
                    print(f"#{memory['id']} [{memory['status']}, {memory['memory_type']}, "
                          f"{memory['subject']}, {memory['evidence_kind']}, "
                          f"可信度 {memory['confidence']:.2f}] {memory['content']}")
                print(f"[本页 {len(memories)} 条；/memories ID 可查看证据]")
        elif command == "/remember":
            memory = memory_store.add_manual(argument)
            print(f"[已保存记忆 #{memory['id']}]")
        elif command == "/correct":
            memory_id, content = argument.split(maxsplit=1)
            memory = memory_store.correct_memory(int(memory_id), content)
            print(f"[已修正为记忆 #{memory['id']}，旧版本不再进入上下文]")
        elif command == "/forget":
            flags = argument.split()
            if not flags or len(flags) > 2 or (len(flags) == 2 and flags[1] != "--purge"):
                raise ValueError("参数无效")
            purge = len(flags) == 2
            found = memory_store.forget_memory(int(flags[0]), purge=purge)
            if found and purge:
                print("[当前数据库中相关记忆、来源完整轮及索引已清除；"
                      "data/backups、系统备份及第三方 API 副本不会自动删除，需单独处理]")
            else:
                print("[记忆已失效，旧证据不再使用]" if found else "[未找到该记忆]")
        elif command == "/consolidate":
            if argument:
                raise ValueError("参数无效")
            show_consolidation_result(memory_service.consolidate())
            print(f"[剩余未处理完整对话：{memory_store.pending_turn_count()} 轮]")
    except (ValueError, KeyError, TypeError):
        print("[命令参数无效、内容为空/过长或记录不能修改；输入 /help 查看用法]")
    except KeyboardInterrupt:
        print("[记忆操作已取消；使用 /memories 检查状态，未完成的提取可重试]")
    except Exception as error:
        print(f"[记忆操作失败: {type(error).__name__}]")
    return True


def show_reflection_result(result):
    status = result.get("status")
    if status == "completed":
        print(f"[反思完成：处理 {result.get('processed_messages', 0)} 条消息；"
              "使用 /reflections、/self、/growth 查看结论与证据]")
    elif status == "empty":
        print("[没有待反思的完整经历]")
    elif status == "disabled":
        print("[反思已关闭；REFLECTION_MODE=manual 或 auto 可启用]")
    elif status == "busy":
        print("[后台反思正在处理；本次不重复发起请求]")
    elif status == "failed":
        print(f"[反思失败: {result.get('error_type', 'ReflectionError')}；聊天与记忆保留，可重试]")


def handle_growth_command(user_input, reflection_service):
    parts = user_input.split(maxsplit=1)
    command = parts[0].lower()
    if command not in {"/reflect", "/self", "/growth", "/reflections"}:
        return False
    if reflection_service is None:
        print("[成长系统初始化失败；聊天仍可继续]")
        return True
    argument = parts[1].strip() if len(parts) > 1 else ""
    store = reflection_service.store
    import json
    try:
        if command == "/reflect":
            if argument:
                raise ValueError("参数无效")
            show_reflection_result(reflection_service.reflect())
        elif command == "/reflections":
            result = store.get_reflection(int(argument)) if argument else store.list_reflections(limit=50)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif command == "/growth":
            if argument:
                raise ValueError("参数无效")
            from autobiographical_narrative import AutobiographicalNarrative
            print(AutobiographicalNarrative(store).render(limit=50))
        else:
            flags = argument.split(maxsplit=2)
            if not flags:
                result = store.list_self(limit=50)
            elif flags[0] == "--versions" and len(flags) == 1:
                result = store.list_versions(limit=50)
            elif flags[0] == "--diff" and len(flags) == 3:
                result = store.diff_versions(int(flags[1]), int(flags[2]))
            elif flags[0] == "--rollback" and len(flags) == 2:
                result = store.rollback(int(flags[1]))
            elif flags[0] == "--retract" and len(flags) == 2:
                result = store.retract_self(flags[1])
            elif flags[0] == "--correct" and len(flags) == 3:
                result = store.correct_self(flags[1], flags[2])
            else:
                raise ValueError("参数无效")
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError):
        print("[成长命令参数无效或目标不存在；输入 /help 查看用法]")
    except KeyboardInterrupt:
        print("[反思已取消；聊天保留，未完成批次可重试]")
    except Exception as error:
        print(f"[成长操作失败: {type(error).__name__}]")
    return True


def main():
    # ========== 1. 读取 API 配置 ==========
    load_dotenv(project_dir / ".env")
    api_key = os.getenv("API_KEY")
    api_base_url = os.getenv("API_BASE_URL")
    api_model = os.getenv("API_MODEL")

    if not all([api_key, api_base_url, api_model]):
        raise ValueError("API 配置不完整，请检查 .env 文件。")
    context_limit = get_context_limit()
    memory_config = get_memory_config()
    reflection_config = get_reflection_config()
    diagnostic_callback = (lambda trace: print("\n[成长诊断] " + json.dumps(
        trace, ensure_ascii=False, separators=(",", ":")))) if memory_config["diagnostics"] else None

    # ========== 2. 初始化语言模型 ==========
    client = OpenAI(
        api_key=api_key,
        base_url=api_base_url,
        timeout=60.0,
        max_retries=0,
    )

    # ========== 3. 恢复最近会话 ==========
    with ExitStack() as resources:
        store = resources.enter_context(ConversationStore(DEFAULT_DB_PATH))
        memory_service = None
        if memory_config["enabled"]:
            try:
                memory_store = resources.enter_context(MemoryStore(DEFAULT_DB_PATH))
                extractor = GeminiMemoryExtractor(
                    client, os.getenv("MEMORY_MODEL") or api_model,
                    timeout=memory_config["timeout"])
                retriever = MemoryRetriever(memory_store,
                                            max_memories=memory_config["max_memories"],
                                            max_chars=memory_config["max_chars"])
                memory_service = MemoryService(memory_store, extractor, retriever,
                                               auto_turns=memory_config["auto_turns"], diagnostics=diagnostic_callback)
            except Exception as error:
                print(f"[记忆初始化失败: {type(error).__name__}；仍可正常聊天]")
        reflection_service = None
        try:
            # Migrate and enforce evidence invalidation even in the off condition.
            from growth_store import GrowthStore
            growth_store = resources.enter_context(GrowthStore(DEFAULT_DB_PATH, evidence_mode=reflection_config["evidence_mode"]))
            engine = OpenAIReflectionEngine(client, os.getenv("REFLECTION_MODEL") or api_model,
                                            timeout=reflection_config["timeout"])
            service_config = {key: value for key, value in reflection_config.items() if key not in {"timeout", "evidence_mode"}}
            reflection_service = resources.enter_context(ReflectionService(growth_store, engine,
                diagnostics=diagnostic_callback, **service_config))
        except Exception as error:
            print(f"[成长初始化失败: {type(error).__name__}；仍可正常聊天]")
        conversation_id = store.get_or_create_latest_conversation()

        print("=" * 45)
        print("Growing Agent - Version 0.4.2 Phase 1")
        print(f"Model: {api_model}")
        print(f"[当前会话 ID: {conversation_id}；上下文最多 {context_limit} 条消息]")
        print("输入 /exit 退出程序")
        print("输入 /reset 或 /new 创建新会话，保留历史记录")
        print(f"[反思模式: {reflection_config['mode']}；自我行为影响: {reflection_config['behavior_enabled']}；"
              f"反思参考: {reflection_config['reflection_context_enabled']}]")
        print("输入 /help 查看记忆与成长管理命令")
        print("=" * 45)

        # ========== 4. 主聊天循环 ==========
        while True:
            if reflection_service is not None:
                show_reflection_result(reflection_service.poll_completed())
            try:
                user_input = input("\nYou: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if user_input.lower() == "/exit":
                print("Goodbye!")
                break
            if user_input.lower() in ("/reset", "/new"):
                conversation_id = store.create_conversation()
                print(f"[已创建新会话 {conversation_id}，旧会话仍保存在数据库中]")
                continue
            if not user_input:
                continue
            if handle_growth_command(user_input, reflection_service):
                continue
            if handle_memory_command(user_input, memory_service):
                if reflection_service is not None:
                    try:
                        reflection_service.store.reconcile()
                    except Exception as error:
                        print(f"[成长证据核对失败: {type(error).__name__}；失效内容不会用于新反思]")
                continue
            if user_input.startswith("/"):
                print("[未知命令；输入 /help 查看用法]")
                continue

            print("\nAI: ", end="", flush=True)
            try:
                send_turn(
                    client,
                    api_model,
                    store,
                    conversation_id,
                    user_input,
                    max_context_messages=context_limit,
                    on_text=lambda text: print(text, end="", flush=True),
                    memory_service=memory_service,
                    reflection_service=reflection_service,
                    diagnostics=diagnostic_callback,
                )
                print()
                if reflection_service is not None:
                    show_reflection_result(reflection_service.schedule_auto())
                if memory_service is not None:
                    try:
                        show_consolidation_result(memory_service.maybe_consolidate())
                    except KeyboardInterrupt:
                        print("[记忆提取已取消；本轮聊天已保存，可以 /consolidate 重试]")
            except KeyboardInterrupt:
                print("\n[请求已取消，本轮对话未保存，可以重试]")
            except IncompleteReplyError as error:
                print(f"\n[{error}]")
            except Exception as error:
                # API 异常可能带请求细节，只展示类型以免回显密钥。
                print(f"\n[请求或保存失败: {type(error).__name__}]")
                print("[本轮对话未保存，可以重试]")


if __name__ == "__main__":
    main()
