"""Pure interpretation of settled request evidence; no I/O, clock or authority.

This module answers three *separate* questions that the resilience audit keeps
apart (GA-RESILIENCE-AUDIT-01 §2):

* is the recorded history trustworthy at all,
* may a *future new* task run now, and
* which capability scope does one finished attempt affect.

It never sends, retries, writes, sleeps, reads configuration or grants budget.
Callers still enforce the reservation ledger, source bindings, identity, role
caps and the instance lock. A settled failure is *not* a success and never
becomes a cached receipt: ``result_for`` keeps refusing every non-returned task.

Two versioned policies exist. ``POLICY_LEGACY`` is the historical behaviour of
the frozen development/exploratory domains: any non-returned terminal, and any
unfinished reservation, stops the whole request domain. ``POLICY_SETTLED`` is
the forward-versioned daily policy used by newly created M1/observation/
conversation domains: a complete, trusted, durably observed failure settles one
attempt and permits *new* work later, while unknown, integrity contradictions
and unfinished reservations keep the domain stopped.
"""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib

from .common import digest

SCHEMA = 'growing-agent-request-settlement-v1'
POLICY_SCHEMA = 'growing-agent-request-settlement-policy-v1'
POLICY_LEGACY = 'legacy-stop-on-any-non-returned-v1'
POLICY_SETTLED = 'm1-settled-failure-v1'
SUBMISSION_ORDER_INTENT_FIRST = 'intent-before-send-v1'

# Per-attempt settlement of one finished (or unfinished) reservation.
RETURNED = 'returned'
SETTLED_FAILURE = 'settled_failure'
TEMPORARILY_UNAVAILABLE = 'temporarily_unavailable'
NOT_SUBMITTED = 'not_submitted'
UNKNOWN = 'unknown'
INTEGRITY_BLOCKED = 'integrity_blocked'
PENDING = 'pending'

BLOCKING = frozenset({UNKNOWN, INTEGRITY_BLOCKED, PENDING})

# Complete-but-unusable business results. They settle the attempt only when the
# same durable transport evidence is intact.
BUSINESS_FAILURE_STATUSES = frozenset({'format_error', 'refused', 'incomplete', 'missing'})
# Statuses that are themselves a transport/identity contradiction. These keep
# the whole trust domain stopped: the recorded bytes cannot be believed.
INTEGRITY_STATUSES = frozenset({'transport_incomplete', 'transport_contract_error',
                                'credential_echo_rejected', 'identity_drift',
                                'redirect_refused'})
# Complete 2xx responses that violated the frozen response contract. They are
# settled failures, never integrity contradictions, once the envelope is trusted.
CONTRACT_FAILURE_STATUSES = frozenset({'observable_model_missing', 'thinking_evidence_missing',
                                       'invalid_usage_type'})
# Temporary provider conditions: a later, separately reserved request may run.
TEMPORARY_HTTP = frozenset({408, 429})
REDACTION_SCHEMA = 'development-transport-redaction-v2'
RETRY_AFTER_LIMIT_SECONDS = 3600

DEFAULT_COOLDOWN = dict(enabled=True, base_seconds=30, max_seconds=300,
                        honor_retry_after=True, steps=(30, 60, 120))


class TransportNotSubmitted(Exception):
    """Raised only when the transport can prove that no request byte was sent."""

    def __init__(self, stage, diagnostic_type):
        self.stage = stage
        self.diagnostic_type = diagnostic_type
        super().__init__('No request bytes were sent [' + str(stage) + ']')


def redaction_contract_error(raw, audit):
    """Interpret new precise redaction metadata; never reinterpret old audits.

    Historical audits without ``redaction_schema`` are read exactly as the old
    readers did; this function never repairs or upgrades them.
    """
    schema = audit.get('redaction_schema')
    if schema is None:
        if any(key in audit for key in ('generic_redaction', 'confidential_material_detected',
                                       'response_safe_sha256', 'response_safe_body_sha256')):
            return True
        return bool(audit.get('credential_redacted'))
    if schema != REDACTION_SCHEMA or type(raw) is not dict:
        return True
    flags = ('credential_redacted', 'generic_redaction', 'confidential_material_detected',
             'response_body_redacted', 'response_headers_redacted', 'response_integrity_error')
    if any(type(audit.get(key)) is not bool for key in flags) or type(raw.get('body')) is not str:
        return True
    wire_hash = audit.get('response_wire_sha256')
    received_bytes, expected_bytes = audit.get('response_body_bytes'), audit.get('expected_body_bytes')
    if (type(audit.get('transport_complete')) is not bool or type(wire_hash) is not str
            or len(wire_hash) != 64 or any(c not in '0123456789abcdef' for c in wire_hash)
            or type(received_bytes) is not int or received_bytes < 0
            or 'expected_body_bytes' not in audit
            or (expected_bytes is not None and (type(expected_bytes) is not int or expected_bytes < 0))):
        return True
    if audit['transport_complete'] and (audit.get('transport_error_type') is not None
            or audit.get('transport_error_reason') is not None
            or (expected_bytes is not None and received_bytes != expected_bytes)):
        return True
    if (audit.get('response_safe_sha256') != digest(raw)
            or audit.get('response_safe_body_sha256') != hashlib.sha256(raw['body'].encode('utf-8')).hexdigest()):
        return True
    if audit['transport_complete'] and not audit['response_body_redacted'] and (
            wire_hash != audit['response_safe_body_sha256'] or received_bytes != len(raw['body'].encode('utf-8'))):
        return True
    changed = audit['response_body_redacted'] or audit['response_headers_redacted']
    scope = audit.get('redaction_scope')
    if (audit['credential_redacted'] != changed or scope not in
            ('none', 'reasoning_only', 'other_or_unverifiable') or (scope == 'none') != (not changed)):
        return True
    if scope == 'reasoning_only' and (not audit['generic_redaction']
            or not audit['response_body_redacted'] or audit['response_headers_redacted']):
        return True
    expected_error = audit['confidential_material_detected'] or (changed and scope != 'reasoning_only')
    return audit['response_integrity_error'] != expected_error or expected_error


RETRY_AFTER_MAX_DIGITS = 10


def retry_after_seconds(headers):
    """Whitelist-validate a Retry-After header; unknown formats are ignored.

    Only a bounded ASCII decimal number of seconds, or a valid HTTP-date
    relative to the response ``Date`` header, is honoured. Everything else
    returns ``None`` so that no local cooldown is invented from unparsable
    provider text, and **no input can raise**: a Unicode digit such as ``²``, a
    five-thousand-digit number, an unparsable date or a non-string value all
    return ``None`` rather than turning a settled failure into ``unknown``.
    """
    if type(headers) is not dict:
        return None
    value = headers.get('retry-after')
    if type(value) is not str or not value.strip():
        return None
    text = value.strip()
    seconds = None
    if text.isascii() and text.isdigit() and len(text) <= RETRY_AFTER_MAX_DIGITS:
        try:
            seconds = int(text)
        except (TypeError, ValueError):
            seconds = None
    if seconds is None:
        try:
            target = parsedate_to_datetime(text)
            if target is None:
                return None
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            date_header = headers.get('date')
            reference = parsedate_to_datetime(date_header) if type(date_header) is str else None
            if reference is None:
                return None
            if reference.tzinfo is None:
                reference = reference.replace(tzinfo=timezone.utc)
            seconds = int((target - reference).total_seconds())
        except (TypeError, ValueError, IndexError, OverflowError, OSError):
            return None
    if type(seconds) is not int or seconds < 0 or seconds > RETRY_AFTER_LIMIT_SECONDS:
        return None
    return seconds


COMPLETE_FRAMINGS = frozenset({'content_length', 'chunked', 'close_delimited'})


def framing_proof_complete(audit):
    """Decide whether the transport proved the *whole wire message* was received.

    Framing is about the bytes on the wire, never about the length of the
    redacted safe body: a legal ``reasoning_only`` redaction changes the safe
    body length while the wire framing stays complete (review R06). A declared
    ``Content-Length`` must equal the bytes actually received; a chunked or
    close-delimited message declares no length, so the transport's own complete
    framing evidence is required instead. Historical audits without a ``framing``
    field stay untrusted (fail closed).
    """
    if type(audit) is not dict or audit.get('transport_complete') is not True:
        return False
    received = audit.get('response_body_bytes')
    if type(received) is not int or received < 0:
        return False
    expected = audit.get('expected_body_bytes')
    if expected is not None:
        return type(expected) is int and expected == received
    framing = audit.get('framing')
    if framing not in COMPLETE_FRAMINGS or framing == 'content_length':
        return False
    return (audit.get('transport_error_type') is None
            and audit.get('transport_error_reason') is None
            and audit.get('error_partial_bytes') == 0)


def comparable_identity(result):
    """The provider identity of a *complete parsed* response, or ``None``.

    Identity is only comparable when the response body actually yielded a model
    name. A complete HTTP error, a truncated transport or an unparsable body has
    no comparable identity, so it must never be rewritten into ``identity_drift``
    (audit F02). A complete 2xx whose business payload is invalid still carries a
    comparable identity and must still be checked (review F05).
    """
    if type(result) is not dict:
        return None
    model = result.get('observable_model')
    if type(model) is not str or not model.strip():
        return None
    return (model, result.get('fingerprint'))


def identity_contradiction(prior_result, result):
    """True only when two *comparable* identities disagree."""
    left, right = comparable_identity(prior_result), comparable_identity(result)
    return bool(left is not None and right is not None and left != right)


def complete_response_evidence(raw, audit, result, *, response_sha256=None, audit_sha256=None,
                               require_error=False):
    """Return trusted complete-response evidence, or ``None`` when untrusted.

    A status code alone never settles anything: the complete framing, the exact
    request binding, a zero-retry single POST, the redaction contract and the
    recorded digests must all agree. With ``require_error`` the envelope must be
    a complete 4xx/5xx rejection that carries no model content; otherwise it
    must be a complete 2xx envelope.
    """
    if type(result) is not dict:
        return None
    if type(raw) is not dict or set(raw) != {'status_code', 'headers', 'body'}:
        return None
    if type(audit) is not dict:
        return None
    code, body = raw.get('status_code'), raw.get('body')
    if type(code) is not int or type(body) is not str:
        return None
    if require_error and not 400 <= code <= 599:
        return None
    if not require_error and not 200 <= code <= 299:
        return None
    body_bytes = body.encode('utf-8')
    if redaction_contract_error(raw, audit):
        return None
    if (audit.get('transport_complete') is not True
            or type(audit.get('internal_retries')) is not int or audit.get('internal_retries') != 0
            or audit.get('redirect_followed') is not False
            or audit.get('error_partial_bytes') != 0
            or audit.get('error_partial_sha256') is not None
            # Framing is proven on the wire; the safe body may legally be
            # shorter or longer than the wire under a reasoning-only redaction.
            or not framing_proof_complete(audit)):
        return None
    if audit.get('request_sha256') != result.get('request_sha256'):
        return None
    if response_sha256 is not None and response_sha256 != digest(raw):
        return None
    if audit_sha256 is not None and audit_sha256 != digest(audit):
        return None
    if require_error and (result.get('content') is not None or result.get('usage') is not None
                          or result.get('finish_reason') is not None):
        return None
    return dict(status_code=code, body_bytes=len(body_bytes),
                retry_after_seconds=retry_after_seconds(raw.get('headers')),
                temporary=bool(code in TEMPORARY_HTTP or 500 <= code <= 599))


def http_failure_evidence(raw, audit, result, *, response_sha256=None, audit_sha256=None):
    """Trusted complete 4xx/5xx rejection evidence; ``None`` when untrusted."""
    if type(result) is not dict or result.get('status') != 'http_error':
        return None
    return complete_response_evidence(raw, audit, result, response_sha256=response_sha256,
                                      audit_sha256=audit_sha256, require_error=True)


def response_evidence(raw, audit, result, *, response_sha256=None, audit_sha256=None):
    """Trusted evidence for any complete response of a non-returned attempt."""
    if type(result) is not dict:
        return None
    status = result.get('status')
    if status == 'http_error':
        return http_failure_evidence(raw, audit, result, response_sha256=response_sha256,
                                     audit_sha256=audit_sha256)
    if status in BUSINESS_FAILURE_STATUSES or status in CONTRACT_FAILURE_STATUSES:
        return complete_response_evidence(raw, audit, result, response_sha256=response_sha256,
                                          audit_sha256=audit_sha256, require_error=False)
    return None


def classify_terminal(result, evidence=None):
    """Classify one durable terminal result into a settlement value."""
    if type(result) is not dict:
        return dict(settlement=INTEGRITY_BLOCKED, reason='malformed_terminal_result')
    status = result.get('status')
    if status == 'returned':
        return dict(settlement=RETURNED, reason='complete_successful_response')
    if status == 'not_submitted':
        return dict(settlement=NOT_SUBMITTED, reason=str(result.get('reason') or 'provably_unsent'))
    if status == 'unknown':
        return dict(settlement=UNKNOWN, reason=str(result.get('reason') or 'outcome_unknown'))
    if status == 'http_error':
        if evidence is None:
            return dict(settlement=INTEGRITY_BLOCKED, reason='untrusted_http_failure_evidence')
        return dict(settlement=(TEMPORARILY_UNAVAILABLE if evidence['temporary'] else SETTLED_FAILURE),
                    reason=('provider_temporarily_unavailable' if evidence['temporary']
                            else 'complete_request_rejection'),
                    status_code=evidence['status_code'],
                    retry_after_seconds=evidence.get('retry_after_seconds'))
    if status in BUSINESS_FAILURE_STATUSES or status in CONTRACT_FAILURE_STATUSES:
        if evidence is None:
            return dict(settlement=INTEGRITY_BLOCKED, reason='untrusted_business_failure_evidence')
        return dict(settlement=SETTLED_FAILURE, reason='complete_business_failure',
                    status_code=evidence['status_code'])
    if status in INTEGRITY_STATUSES:
        return dict(settlement=INTEGRITY_BLOCKED, reason='transport_or_identity_contradiction')
    return dict(settlement=INTEGRITY_BLOCKED, reason='unrecognised_terminal_status')


def policy_config(config=None):
    """Return the frozen cooldown configuration for a policy block."""
    result = dict(DEFAULT_COOLDOWN)
    if type(config) is dict:
        for key in ('enabled', 'base_seconds', 'max_seconds', 'honor_retry_after'):
            if key in config:
                result[key] = config[key]
        if 'steps' in config:
            result['steps'] = tuple(config['steps'])
    if type(result['base_seconds']) is not int or result['base_seconds'] < 0:
        raise ValueError('Invalid cooldown base')
    if type(result['max_seconds']) is not int or result['max_seconds'] < result['base_seconds']:
        raise ValueError('Invalid cooldown maximum')
    if type(result['enabled']) is not bool or type(result['honor_retry_after']) is not bool:
        raise ValueError('Invalid cooldown flag')
    if not result['steps'] or any(type(step) is not int or step < 0 for step in result['steps']):
        raise ValueError('Invalid cooldown steps')
    return result


def cooldown_delay(consecutive, retry_after, config):
    """Bounded delay for the newest temporary failure; never a busy loop."""
    if not config['enabled']:
        return 0
    if config['honor_retry_after'] and type(retry_after) is int and retry_after >= 0:
        return min(retry_after, config['max_seconds'])
    steps = config['steps']
    index = max(0, min(max(1, consecutive) - 1, len(steps) - 1))
    return min(max(steps[index], config['base_seconds']), config['max_seconds'])


def _parse_utc(value):
    if type(value) is not str:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _utc(value):
    parsed = _parse_utc(value)
    return None if parsed is None else parsed.isoformat()


def settlement_report(entries, *, policy=POLICY_LEGACY, pending=(), now_utc=None,
                      cooldown=None, policy_schema=None):
    """Derive per-attempt settlement and the future-work admission from evidence.

    ``entries`` are dicts ``dict(attempt=int, task_id=str, result=dict,
    evidence=dict|None, created_at_utc=str)`` for every *durable* terminal.
    ``pending`` are reserved attempts without any terminal event. The function is
    deterministic for a fixed ledger and a fixed ``now_utc``.
    """
    if policy not in (POLICY_LEGACY, POLICY_SETTLED):
        raise ValueError('Unknown settlement policy')
    config = policy_config(cooldown)
    attempts, task_states = [], {}
    for entry in entries:
        result = entry.get('result')
        classified = classify_terminal(result, entry.get('evidence'))
        record = dict(attempt=entry.get('attempt'), task_id=entry.get('task_id'),
                      settlement=classified['settlement'], reason=classified['reason'],
                      created_at_utc=_utc(entry.get('created_at_utc')),
                      status=(result or {}).get('status') if type(result) is dict else None)
        for key in ('status_code', 'retry_after_seconds'):
            if key in classified:
                record[key] = classified[key]
        attempts.append(record)
        task = entry.get('task_id')
        if type(task) is str and task not in task_states:
            # One task identity is reserved once only; the first state stands.
            task_states[task] = dict(attempt=record['attempt'], settlement=record['settlement'],
                                     resend_permitted=False,
                                     result_available=record['settlement'] == RETURNED)
    for attempt in sorted(pending):
        attempts.append(dict(attempt=attempt, task_id=None, settlement=PENDING,
                             reason='unfinished_reservation', status=None, created_at_utc=None))
    attempts.sort(key=lambda row: (row['attempt'] if type(row['attempt']) is int else 0))
    counts = {}
    for record in attempts:
        counts[record['settlement']] = counts.get(record['settlement'], 0) + 1
    reasons = []
    if policy == POLICY_LEGACY:
        failures = [r for r in attempts if r['settlement'] != RETURNED]
        if failures:
            reasons.append(dict(code='legacy_failure_stops_domain', scope='request_domain',
                                attempts=sorted(r['attempt'] for r in failures
                                                if r['settlement'] != PENDING),
                                reason='Historical policy stops the domain after any non-returned attempt'))
        blocked = bool(failures)
    else:
        for record in attempts:
            if record['settlement'] == PENDING:
                reasons.append(dict(code='unfinished_reservation', scope='request_domain',
                                    attempts=[record['attempt']],
                                    reason='A reservation has no durable terminal event'))
            elif record['settlement'] == UNKNOWN:
                reasons.append(dict(code='unknown_outcome', scope='request_domain',
                                    attempts=[record['attempt']],
                                    reason='A submitted request has no durable result; no replay'))
            elif record['settlement'] == INTEGRITY_BLOCKED:
                reasons.append(dict(code='integrity_contradiction', scope='trust_domain',
                                    attempts=[record['attempt']],
                                    reason='Transport, redaction or identity evidence is contradictory'))
        blocked = bool(reasons)
    # Cooldown applies only when the newest finished attempt is a temporary
    # provider condition; a later success clears it. No polling loop exists.
    consecutive, newest = 0, None
    for record in attempts:
        if record['settlement'] == PENDING:
            continue
        if record['settlement'] == RETURNED:
            consecutive, newest = 0, record
        elif record['settlement'] in (TEMPORARILY_UNAVAILABLE, SETTLED_FAILURE):
            consecutive, newest = consecutive + 1, record
        else:
            newest = record
    cooldown_until, remaining = None, 0
    if (policy == POLICY_SETTLED and newest is not None
            and newest['settlement'] == TEMPORARILY_UNAVAILABLE):
        started = _parse_utc(newest.get('created_at_utc'))
        if started is not None:
            delay = cooldown_delay(consecutive, newest.get('retry_after_seconds'), config)
            until = started.timestamp() + delay
            cooldown_until = datetime.fromtimestamp(until, timezone.utc).isoformat()
            reference = _parse_utc(now_utc)
            if reference is not None:
                remaining = max(0, int(round(until - reference.timestamp())))
    allowed = (not blocked) and remaining <= 0
    admission = 'blocked' if blocked else ('cooling_down' if remaining > 0 else 'ready')
    settled = [r for r in attempts if r['settlement'] == SETTLED_FAILURE]
    temporary = [r for r in attempts if r['settlement'] == TEMPORARILY_UNAVAILABLE]
    return dict(schema=SCHEMA, policy=policy, policy_schema=policy_schema,
                policy_version=policy, attempts=attempts, counts=counts,
                pending_attempts=sorted(pending),
                settled_failure_attempts=sorted(r['attempt'] for r in settled),
                temporarily_unavailable_attempts=sorted(r['attempt'] for r in temporary),
                unknown_attempts=sorted(r['attempt'] for r in attempts if r['settlement'] == UNKNOWN),
                integrity_blocked_attempts=sorted(
                    r['attempt'] for r in attempts if r['settlement'] == INTEGRITY_BLOCKED),
                not_submitted_attempts=sorted(
                    r['attempt'] for r in attempts if r['settlement'] == NOT_SUBMITTED),
                returned_attempts=sorted(r['attempt'] for r in attempts if r['settlement'] == RETURNED),
                task_states=task_states, blocking_reasons=reasons, blocked=blocked,
                raw_blocked=bool(attempts and any(r['settlement'] != RETURNED for r in attempts)),
                cooldown_until_utc=cooldown_until, cooldown_remaining_seconds=remaining,
                admission=admission, future_task_permitted=allowed,
                resend_permitted=False, retries=0,
                cooldown_config=dict(config, steps=list(config['steps'])))


def journal_entries(events):
    """Build settlement entries from already authenticated journal events.

    ``events`` are validated ``{"event":..,"data":..}`` rows. No hash chain is
    re-derived here; callers pass only journals their own validators accept.
    """
    reservations = {row['data'].get('attempt'): row['data'] for row in events
                    if row['event'] == 'reserved'}
    responses = {row['data'].get('attempt'): row['data'] for row in events
                 if row['event'] == 'response'}
    terminals = []
    for row in events:
        if row['event'] != 'terminal':
            continue
        data = row['data']
        attempt = data.get('attempt')
        result = data.get('result')
        response = responses.get(attempt)
        evidence = None
        if response is not None and type(result) is dict:
            evidence = response_evidence(response.get('raw'), response.get('transport_audit'), result,
                                         response_sha256=response.get('raw_sha256'),
                                         audit_sha256=response.get('audit_sha256'))
        terminals.append(dict(attempt=attempt,
                              task_id=(reservations.get(attempt) or {}).get('task_id'),
                              result=result, evidence=evidence,
                              created_at_utc=row.get('created_at_utc')))
    pending = sorted(set(reservations) - {row['data'].get('attempt') for row in events
                                          if row['event'] == 'terminal'})
    return terminals, pending


def interpret_journal(events, *, policy=POLICY_LEGACY, now_utc=None, cooldown=None,
                      policy_schema=None):
    """Convenience wrapper: authenticated journal events -> settlement report."""
    terminals, pending = journal_entries(events)
    return settlement_report(terminals, policy=policy, pending=pending, now_utc=now_utc,
                             cooldown=cooldown, policy_schema=policy_schema)


def plan_policy_block(config=None):
    """Forward-versioned policy block frozen into a newly created plan."""
    frozen = policy_config(config)
    return dict(schema=POLICY_SCHEMA, version=POLICY_SETTLED,
                submission_order=SUBMISSION_ORDER_INTENT_FIRST,
                cooldown=dict(frozen, steps=list(frozen['steps'])),
                automatic_retry=False, retries=0, redirects=False)


def validate_plan_policy(block):
    """Return the frozen policy block rebuilt from ``block``, or raise on drift."""
    if type(block) is not dict or block.get('schema') != POLICY_SCHEMA:
        raise ValueError('Settlement policy block schema changed')
    if block.get('version') != POLICY_SETTLED:
        raise ValueError('Unknown settlement policy version')
    if block.get('submission_order') != SUBMISSION_ORDER_INTENT_FIRST:
        raise ValueError('Settlement policy submission order changed')
    if (block.get('automatic_retry') is not False or block.get('retries') != 0
            or block.get('redirects') is not False):
        raise ValueError('Settlement policy cannot enable retries or redirects')
    return plan_policy_block(block.get('cooldown'))
