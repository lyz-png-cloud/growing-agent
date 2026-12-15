"""Memory use cases; replaceable extractor/retriever, no CLI or API dependency."""

import hashlib
import json
import time

from diagnostic_events import emit_diagnostic, failure_metadata, source_snapshot
from memory_retrieval import MemoryRetriever, REFERENCE_RULES


class MemoryService:
    def __init__(self, store, extractor, retriever=None, auto_turns=8,
                 max_batch_turns=8, max_batch_chars=24000, retry_cooldown=60, diagnostics=None):
        if min(auto_turns, max_batch_turns, max_batch_chars) < 1:
            raise ValueError("记忆批次限制必须是正整数。")
        self.store = store
        self.extractor = extractor
        self.retriever = retriever or MemoryRetriever(store)
        self.auto_turns = auto_turns
        self.max_batch_turns = max_batch_turns
        self.max_batch_chars = max_batch_chars
        self.retry_cooldown = retry_cooldown
        self._retry_after = 0.0
        self.diagnostics = diagnostics

    def context_for(self, user_input, history=(), trace=None) -> str | None:
        try:
            if trace is not None and type(self.retriever) is MemoryRetriever:
                memories = self.retriever.retrieve(user_input, history, trace=trace)
                context = self.retriever.format_context(memories, trace=trace)
            else:
                memories = self.retriever.retrieve(user_input, history)
                context = self.retriever.format_context(memories)
        except Exception as error:
            if trace is not None:
                trace.update(failure_metadata(error, "retrieval"))
            raise
        if trace is not None:
            trace.update(retrieved_ids=[m["id"] for m in memories],
                         search_backend="fts5" if self.store.fts_enabled else "terms")
        return context

    def record_context_usage(self, connection, conversation_id, context):
        """Trace actual injected references atomically with the completed reply."""
        if not context.startswith(REFERENCE_RULES):
            raise ValueError("无效的记忆上下文来源。")
        references = json.loads(context[len(REFERENCE_RULES):])["memory_references"]
        memory_ids = [record["id"] for record in references]
        self.store.record_context_usage(memory_ids, conversation_id, connection=connection)

    def temporal_context_for(self, interval, trace=None):
        """Event time is distinct from the date a chat message was recorded."""
        from conversation_recall import LOCAL_TIMEZONE
        start, end = interval
        local_day = start.astimezone(LOCAL_TIMEZONE).date().isoformat()
        rows = self.store._connection.execute("""SELECT id FROM memories WHERE status='active'
            AND (event_time=? OR (length(event_time)>10 AND julianday(event_time)>=julianday(?)
                 AND julianday(event_time)<julianday(?))) ORDER BY event_time DESC,id DESC LIMIT ?""",
            (local_day, start.isoformat(), end.isoformat(), self.retriever.max_memories)).fetchall()
        memories = [self.store.get_memory(row[0]) for row in rows]
        if trace is not None:
            trace.update(retrieved_ids=[m["id"] for m in memories], search_backend="event_time")
        return self.retriever.format_context(memories)

    def consolidate(self, *, messages=None, source_authority=None) -> dict:
        """One bounded batch; failures leave both chats and the checkpoint intact."""
        report = dict(stage="memory_extraction", attempt_count=1, adapter_invocation_count=0,
                      model_request_count=0, saved_count=0, candidate_count=None,
                      validated_candidate_count=None, validation_semantics="whole_batch_atomic",
                      source_evidence_status="not_checked")
        failed_stage = "pending_sources"

        def finish(result):
            report["status"] = result["status"]
            emit_diagnostic(self.diagnostics, report)
            return result

        try:
            if messages is None:
                if source_authority is not None:
                    raise ValueError('An explicit social source batch is required')
                messages = self.store.pending_messages(
                    max_turns=self.max_batch_turns, max_chars=self.max_batch_chars)
            else:
                raise ValueError("External social batches are unavailable in the standalone edition.")
            if not messages:
                report.update(candidate_count=0, validated_candidate_count=0, reason_code="no_pending_sources")
                return finish({"status": "empty"})
            if self.diagnostics is not None:
                report.update(source_snapshot(messages), source_evidence_status="pending_snapshot")
            failed_stage = "existing_candidates"
            existing = self.store.candidates_for_extraction(messages, limit=20,
                                                            max_chars=6000)
            failed_stage = "extractor"
            report["adapter_invocation_count"] = 1
            report["model_request_count"] = None
            candidates = self.extractor.extract(messages, existing)
            count = len(candidates) if isinstance(candidates, (list, tuple)) else None
            report.update(candidate_count=count, validated_candidate_count=count,
                          rejected_candidate_count=0)
            adapter_report = getattr(self.extractor, "last_diagnostics", None)
            report["model_request_count"] = adapter_report.get("model_request_count") if isinstance(adapter_report, dict) else None
            serialized = json.dumps(messages, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"))
            batch_key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            failed_stage = "save"
            options = {'source_authority': source_authority} if source_authority is not None else {}
            result = self.store.apply_extraction(messages, candidates, batch_key, **options)
            self._retry_after = 0
            report.update(saved_count=result.get("created", 0), updated_count=result.get("updated", 0),
                          memory_ids=result.get("memory_ids", []), deduplicated_count=result.get("deduplicated", 0),
                          skipped_candidate_count=result.get("skipped", 0),
                          batch_key=batch_key, processed_messages=len(messages),
                          source_evidence_status="storage_verified")
            return finish({**result, "status": "completed", "processed_messages": len(messages)})
        except Exception as error:
            self._retry_after = time.monotonic() + self.retry_cooldown
            # Never return third-party exception text or extracted/private content.
            adapter_report = getattr(self.extractor, "last_diagnostics", None)
            if failed_stage == "extractor" and isinstance(adapter_report, dict):
                for key in ("model_request_count", "candidate_count", "validated_candidate_count",
                            "rejected_candidate_count", "failed_stage", "reason_code",
                            "exception_category", "validation_error_type"):
                    if key in adapter_report:
                        report[key] = adapter_report[key]
                failed_stage = adapter_report.get("failed_stage") or failed_stage
            report.update(failure_metadata(error, failed_stage))
            if report["reason_code"] in {"source_snapshot_changed", "source_evidence_invalidated"}:
                report["source_evidence_status"] = "invalidated"
            elif report["reason_code"] in {"invalid_source_quote", "unprovided_source_id", "missing_source_quotes"}:
                report["source_evidence_status"] = "candidate_evidence_invalid"
            return finish({"status": "failed", "error_type": type(error).__name__})

    def maybe_consolidate(self) -> dict:
        """Called after a saved turn; at most one request per eligible turn."""
        try:
            if (time.monotonic() < self._retry_after
                    or self.store.pending_turn_count() < self.auto_turns):
                emit_diagnostic(self.diagnostics, dict(stage="memory_extraction", status="deferred",
                    attempt_count=0, model_request_count=0, saved_count=0,
                    reason_code="cooldown_or_trigger_not_met"))
                return {"status": "deferred"}
            return self.consolidate()
        except Exception as error:
            self._retry_after = time.monotonic() + self.retry_cooldown
            emit_diagnostic(self.diagnostics, dict(stage="memory_extraction", status="failed",
                attempt_count=0, model_request_count=0, saved_count=0,
                **failure_metadata(error, "trigger")))
            return {"status": "failed", "error_type": type(error).__name__}
