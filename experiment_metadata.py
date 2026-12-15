"""Safe metadata for bounded synthetic runs, without credentials or DB access.

Only explicitly supplied synthetic responses are audited. Missing provider
fields remain null; a returned model name is never treated as a revision.
"""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import uuid


PROTOCOL_VERSION = "growing-agent-v042-phase1-observability-1"
NO_SELF_TREATMENT = "Self-Model treatment not delivered; behavioral effect not estimable."
AUDIT_CONTENT_LIMIT = 32000
_SECRET_FIELD = re.compile(r"(?:api[_-]?key|authorization|access[_-]?token|refresh[_-]?token|password|secret|credential)", re.I)
_PARAMETERS = ("temperature", "max_tokens", "max_completion_tokens", "top_p", "seed", "stream", "response_format", "timeout", "reasoning_effort")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def redact_text(value, secrets=(), _decode_tokens=True, *, _generic_fields=True,
                _credential_patterns=True):
    """Sanitize text; internal switches allow independent transport classification.

    Defaults retain the historical diagnostic policy. Disabling generic field
    matching still removes supplied secrets and concrete credential patterns.
    """
    if not isinstance(value, str):
        return value
    for secret in secrets:
        if isinstance(secret, str) and secret:
            value = value.replace(secret, "[REDACTED]")
            # A malformed or cut-off JSON string may never form a decodable
            # string token. Match equivalent JSON escapes directly, including
            # mixed literal/Unicode characters and surrogate pairs, before any
            # audit-size truncation can split a credential.
            parts = []
            for character in secret:
                escaped = json.dumps(character, ensure_ascii=True)[1:-1]
                alternatives = {re.escape(character), re.escape(escaped)}
                if ord(character) <= 0xffff:
                    unicode_escape = "\\u" + format(ord(character), "04x")
                    alternatives.add(re.escape(unicode_escape))
                if character == "/":
                    alternatives.add(re.escape("\\/"))
                parts.append("(?:" + "|".join(sorted(alternatives)) + ")")
            value = re.sub("".join(parts), "[REDACTED]", value, flags=re.I)
    if _credential_patterns:
        value = re.sub(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", value, flags=re.I)
        value = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", value)
    if _decode_tokens:
        # Even malformed JSON can contain complete string tokens. Decode these
        # locally so escaped echoes of a known credential cannot evade removal.
        def token(match):
            try:
                decoded = json.loads(match[0])
            except (TypeError, ValueError):
                return match[0]
            redacted = redact_text(decoded, secrets, _decode_tokens=False,
                _generic_fields=_generic_fields, _credential_patterns=_credential_patterns)
            return json.dumps(redacted, ensure_ascii=False) if decoded != redacted else match[0]
        value = re.sub(r'"(?:\\.|[^"\\])*"', token, value)
    if not _generic_fields:
        return value
    # In malformed JSON a credential field can hold a container. Its full
    # extent cannot be trusted, so suppress the remaining raw suffix. A valid
    # response is subsequently reconstructed from its sanitized parsed value.
    for match in re.finditer(r'"((?:\\.|[^"\\])*)"\s*:\s*(?=[{\[])', value):
        try:
            key = json.loads('"' + match[1] + '"')
        except (TypeError, ValueError):
            continue
        if _SECRET_FIELD.search(key):
            value = value[:match.end()] + '"[REDACTED]"'
            break
    def json_field(match):
        try:
            key = json.loads('"' + match[1] + '"')
        except (TypeError, ValueError):
            return match[0]
        return '"' + match[1] + '": "[REDACTED]"' if _SECRET_FIELD.search(key) else match[0]
    value = re.sub(r'"((?:\\.|[^"\\])*)"\s*:\s*("(?:\\.|[^"\\])*"|[^,}\s]+)', json_field, value)
    # Covers JSON and malformed JSON; sanitization must precede parse failure.
    value = re.sub(r'(?i)(["\']?(?:api[_-]?key|authorization|access[_-]?token|refresh[_-]?token|password|secret|credential)["\']?\s*[:=]\s*)(["\'])(.*?)(\2)',
                   lambda m: m[1] + m[2] + "[REDACTED]" + m[2], value)
    value = re.sub(r"(?im)(\b(?:api[_-]?key|authorization|access[_-]?token|password|secret)\s*[:=]\s*)(?![\"'])[A-Za-z0-9._~+/=-]+",
                   r"\1[REDACTED]", value)
    return value


def sanitize(value, secrets=(), _depth=0):
    """Redact recursively, preserving bounded, JSON-compatible audit evidence."""
    if _depth > 40:
        return "[DEPTH_LIMIT]"
    if isinstance(value, dict):
        return {redact_text(str(key), secrets): "[REDACTED]" if _SECRET_FIELD.search(str(key)) else
                sanitize(item, secrets, _depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item, secrets, _depth + 1) for item in value]
    if isinstance(value, str):
        return redact_text(value, secrets)
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    return None


def canonical_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def new_run_metadata(project_dir, materials, *, protocol=PROTOCOL_VERSION):
    """Hash current allowlisted source files NOW; never trust old manifests."""
    root = Path(project_dir)
    source_files = sorted(list(root.glob("*.py")) + list((root / "tests").glob("*.py")) + [
        root / "validation_artifacts" / "v041" / name for name in
        ("diagnose_learning.py", "finalize_validation.py", "recheck_retrieval.py", "reflection_format_recheck.py")])
    manifest = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in source_files if path.is_file() and not path.is_symlink()}
    return {"run_id": str(uuid.uuid4()), "protocol_version": protocol,
            "source_snapshot": {"kind": "current_source_sha256", "id": canonical_hash(manifest),
                                "files": manifest, "captured_at": utc_now()},
            "test_materials_sha256": canonical_hash(materials), "started_at": utc_now(), "ended_at": None}


def _field(value, name):
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def request_event(call, options, *, kind=None, context=None):
    alias = options.get("model")
    event = {"call": call, "request_order": call, "started_at": utc_now(), "ended_at": None,
             "status": "started", "stream": bool(options.get("stream")),
             "structured": bool(options.get("response_format")),
             "model_request_alias": redact_text(alias) if isinstance(alias, str) else None,
             "api_parameters": sanitize({key: options[key] for key in _PARAMETERS if key in options}),
             "token_usage": None, "token_usage_status": "unavailable",
             "provider_model_revision": None, "provider_revision_status": "unavailable",
             "provider_system_fingerprint": None, "failure_category": None}
    # Record only the effective provider controls, never arbitrary extra_body
    # fields (which can contain credentials or private provider-specific data).
    extra = options.get("extra_body")
    if isinstance(extra, dict):
        thinking = extra.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") in ("enabled", "disabled"):
            event["api_parameters"]["thinking"] = {"type": thinking["type"]}
        if "reasoning_effort" in extra:
            event["api_parameters"]["reasoning_effort"] = sanitize(extra["reasoning_effort"])
    if kind:
        event["kind"] = kind
    if context:
        event["experiment_context"] = sanitize({key: context[key] for key in
            ("run_id", "condition", "scenario", "repeat", "phase", "stage", "probe") if key in context})
    return event


def observe_response(event, response):
    usage = _field(response, "usage")
    if usage is not None:
        tokens = {key: value if type(value := _field(usage, key)) is int and value >= 0 else None
                  for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        if any(value is not None for value in tokens.values()):
            event.update(token_usage=tokens, token_usage_status="reported" if all(
                value is not None for value in tokens.values()) else "reported_partial")
    # Only an explicit revision field qualifies. `model` and fingerprint do not.
    revision = _field(response, "provider_model_revision") or _field(response, "model_revision")
    if isinstance(revision, str) and revision.strip() and len(revision) <= 200:
        event.update(provider_model_revision=redact_text(revision), provider_revision_status="reported")
    fingerprint = _field(response, "system_fingerprint")
    if isinstance(fingerprint, str) and len(fingerprint) <= 200:
        event["provider_system_fingerprint"] = redact_text(fingerprint)


def failure_category(error):
    name = type(error).__name__
    if "Timeout" in name:
        return "timeout"
    if name in ("AuthenticationError", "PermissionDeniedError"):
        return "authentication_or_permission"
    if name == "RateLimitError":
        return "rate_limit"
    if "Connection" in name:
        return "connection"
    if "BudgetExceeded" in name:
        return "budget_exhausted"
    return "provider_or_transport_failure"


def safe_error_type(error):
    name = type(error).__name__
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", name) else "Exception"


def _validation_code(error):
    from diagnostic_events import failure_metadata
    return failure_metadata(error, "validation")["reason_code"]


def structured_response_audit(call, response, request, secrets=()):
    """Retain safe synthetic output and replay *local* strict validation only.

    The audit never changes the adapter result, DB or API request count. Local
    validation is marked independently of subsequent transactional persistence.
    """
    choices = _field(response, "choices") or ()
    first = choices[0] if choices else None
    content = _field(_field(first, "message"), "content")
    reason = _field(first, "finish_reason")
    safe_content = redact_text(content, secrets) if isinstance(content, str) else None
    oversized = isinstance(content, str) and (
        len(content) > AUDIT_CONTENT_LIMIT or len(safe_content) > AUDIT_CONTENT_LIMIT)
    raw = safe_content[:AUDIT_CONTENT_LIMIT] if isinstance(safe_content, str) else None
    audit = {"call": call, "finish_reason": reason if reason in ("stop", "length", "content_filter", "tool_calls") else None,
             "content": raw, "truncated_for_audit": oversized,
             "parsed_json": None, "json_parse_status": "invalid_or_missing",
             "parse_error_type": None, "parse_error_code": None,
             "validation_status": "not_run", "validation_error_type": None, "validation_error_code": None}
    if oversized:
        # A partial JSON prefix is evidence of size exclusion, never a parsed
        # response. The production adapter still receives the full original.
        audit.update(json_parse_status="unavailable_audit_size_limit",
                     parse_error_code="audit_size_limit", validation_status="not_run_audit_size_limit")
        return audit
    try:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError("duplicate")
                result[key] = value
            return result
        def nonfinite(_value):
            raise ValueError("nonfinite")
        payload = json.loads(content, object_pairs_hook=pairs, parse_constant=nonfinite)
        safe_payload = sanitize(payload, secrets)
        safe_serialized = json.dumps(safe_payload, ensure_ascii=False, separators=(",", ":"))
        if len(safe_serialized) > AUDIT_CONTENT_LIMIT:
            audit.update(json_parse_status="unavailable_audit_size_limit", parse_error_code="audit_size_limit",
                         validation_status="not_run_audit_size_limit", truncated_for_audit=True)
            return audit
        audit.update(parsed_json=safe_payload, json_parse_status="parsed")
        # Parsed secrets must be removed even if the original text used escapes.
        if audit["parsed_json"] != payload:
            audit["content"] = safe_serialized
    except (TypeError, ValueError, RecursionError) as error:
        audit.update(parse_error_type=safe_error_type(error), parse_error_code=
                     "duplicate_field" if str(error) == "duplicate" else
                     "nonfinite_value" if str(error) == "nonfinite" else "invalid_or_missing_json")
        return audit
    if reason != "stop" or len(choices) != 1 or _field(_field(first, "message"), "refusal"):
        audit.update(validation_status="rejected", validation_error_code="incomplete_or_refused_response")
        return audit
    try:
        data = json.loads(request["messages"][-1]["content"])
        if "existing_memories" in data:
            from memory_extraction import validate_extraction_result
            validate_extraction_result(payload, data["messages"], data["existing_memories"])
        elif "related_memories" in data and "existing_self" in data:
            from reflection_models import validate_reflection_result
            validate_reflection_result(payload, data["messages"], data["related_memories"], data["existing_self"])
        else:
            audit["validation_status"] = "unavailable_request_protocol"
            return audit
        audit["validation_status"] = "accepted_by_local_validator"
    except Exception as error:
        audit.update(validation_status="rejected", validation_error_type=safe_error_type(error),
                     validation_error_code=_validation_code(error))
    return audit


def injection_counts(traces):
    """Count committed actual reference IDs, never infer understanding."""
    totals = {"memory": 0, "reflection": 0, "self_model": 0}
    for trace in traces:
        if not isinstance(trace, dict) or trace.get("status") != "committed":
            continue
        context = trace.get("context_injection", {})
        categories = context.get("categories", {}) if isinstance(context, dict) else {}
        for category, name in (("memory", "memory"), ("reflection", "reflection"), ("self", "self_model")):
            record = categories.get(category, {})
            if isinstance(record, dict) and isinstance(record.get("injected_ids"), list):
                totals[name] += len(record["injected_ids"])
        # Legacy trace fields expose memory only; growth is taken from requests.
        if not categories and isinstance(trace.get("injected_ids"), list):
            totals["memory"] += len(trace["injected_ids"])
    return totals
