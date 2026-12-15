"""One exact, observed native-tool-call response -> one undispatched decision.

This module is pure: no I/O, no clock, no transport, no authority and no
dispatch.  The wire codec (``live.py`` ``OpenAICompatibleCodec.response``)
already classifies every complete non-``stop`` finish reason as ``incomplete``;
this module never rewrites that settlement and never turns an empty final
content into Assistant text.  It only:

* recognizes the single response shape actually observed in the longitudinal
  autonomous-life ledger (one choice, no refusal, ``finish_reason='tool_calls'``,
  exactly empty final content and one structurally complete native function
  call), and
* authenticates that shape against the already-validated request journal
  (single submission, HTTP 2xx, complete framing, request binding, redaction
  contract, provider identity and the exact terminal result).

The native envelope, its tool arguments and any hidden reasoning stay in the
protected API ledger.  The evidence returned here carries identifiers, hashes
and the short program feedback only; it never copies tool arguments or
reasoning and never authorizes a tool.

Anything else - truncation, unknown/integrity/identity errors, refusal, mixed
content, several calls or any other unmatched body - is not recognized here and
keeps the existing stop/settlement behaviour.
"""
from .common import canonical, digest, parse_json
from . import request_settlement

REASON = 'unexpected_native_tool_calls'
FEEDBACK = '请把一个动作 JSON 写在最终正文中。本次提出的工具未执行'
SCHEMA = 'growing-agent-native-tool-call-rejection-v1'
SHAPE = 'single_empty_content_native_function_call'
ERROR_MESSAGE = ('The complete response carried its only proposal as one native '
                 'message.tool_calls function call while the final content was empty.')
NEXT_DECISION = ('Inspect this diagnostic and submit a new original action in the final '
                 'content. It spends a new request. The proposed native tool did not execute.')
RESULT_SUMMARY = ('未派发：最终正文为空，原生工具调用未执行。'
                  '请把一个动作 JSON 写在最终正文中。本次提出的工具未执行')

# Exact evidence fields.  The diagnostic tool and the event validator rebuild
# this mapping instead of trusting a caller-supplied dictionary.
EVIDENCE_FIELDS = (
    'schema', 'reason', 'shape', 'task_id', 'kind', 'attempt', 'request_sha256',
    'response_sha256', 'transport_audit_sha256', 'terminal_result_sha256',
    'response_event_sha256', 'terminal_event_sha256', 'request_id', 'finish_reason',
    'final_content', 'final_content_present', 'function_calls', 'feedback')

_OBSERVED_CALL_FIELDS = frozenset({'id', 'type', 'function'})
_OBSERVED_FUNCTION_FIELDS = frozenset({'name', 'arguments'})
_COMPARED_RESULT_FIELDS = (
    'status', 'content', 'finish_reason', 'usage', 'observable_model', 'fingerprint',
    'server_time', 'inconsistencies', 'provider_identity', 'underlying_model_revision',
    'request_id', 'reasoning_present', 'reasoning_field', 'reasoning_characters',
    'final_content_present')


def _sha(value):
    return (type(value) is str and len(value) == 64
            and all(character in '0123456789abcdef' for character in value))


def _text(value, limit):
    return (type(value) is str and bool(value.strip())
            and len(value) <= limit and '\x00' not in value)


def _row_sha(row):
    return digest({key: value for key, value in row.items() if key != 'sha256'})


def response_shape(body):
    """Return the one recognized shape, or ``None`` for every other body.

    Strict on purpose (the observed shape only): unknown call fields, a legacy
    ``function_call`` sibling, whitespace-only or non-empty content, a missing
    or malformed argument string and several calls all stay unmatched.
    """
    if type(body) is not dict:
        return None
    choices = body.get('choices')
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        return None
    choice = choices[0]
    if choice.get('finish_reason') != 'tool_calls':
        return None
    message = choice.get('message')
    if type(message) is not dict or message.get('refusal'):
        return None
    if message.get('role') != 'assistant':
        return None
    if message.get('content') != '' or 'function_call' in message:
        return None
    calls = message.get('tool_calls')
    if type(calls) is not list or len(calls) != 1:
        return None
    call = calls[0]
    if type(call) is not dict or set(call) != _OBSERVED_CALL_FIELDS:
        return None
    if call.get('type') != 'function' or not _text(call.get('id'), 256):
        return None
    function = call.get('function')
    if type(function) is not dict or set(function) != _OBSERVED_FUNCTION_FIELDS:
        return None
    if not _text(function.get('name'), 200) or type(function.get('arguments')) is not str:
        return None
    try:
        if type(parse_json(function['arguments'])) is not dict:
            return None
    except (ValueError, TypeError):
        return None
    return dict(shape=SHAPE, finish_reason='tool_calls', final_content='', function_calls=1)


def rejection_evidence(journal, reservation, *, request_sha256, observe):
    """Authenticate one completed agent response from its own validated journal.

    ``journal`` are the API's already hash-chained ``{"event","data","sha256"}``
    rows; ``reservation`` is the exact reservation record for the task; and
    ``observe`` re-derives the pure normalized result from the raw response.
    Returns ``None`` for every response that is not the one recognized shape or
    whose durable evidence is not complete and consistent.  It never sends,
    rewrites a terminal, or reads anything outside the supplied journal.
    """
    if type(journal) is not list or type(reservation) is not dict:
        return None
    task_id, kind, attempt = reservation.get('task_id'), reservation.get('kind'), reservation.get('attempt')
    if kind != 'agent' or not _text(task_id, 200) or type(attempt) is not int or attempt < 1:
        return None
    intents = [row for row in journal if row.get('event') == 'submission_intent'
               and row.get('data', {}).get('attempt') == attempt]
    responses = [row for row in journal if row.get('event') == 'response'
                 and row.get('data', {}).get('attempt') == attempt]
    terminals = [row for row in journal if row.get('event') == 'terminal'
                 and row.get('data', {}).get('attempt') == attempt]
    if len(intents) != 1 or len(responses) != 1 or len(terminals) != 1:
        return None
    response, terminal = responses[0], terminals[0]
    if not isinstance(response.get('data'), dict) or not isinstance(terminal.get('data'), dict):
        return None
    if response.get('sha256') != _row_sha(response) or terminal.get('sha256') != _row_sha(terminal):
        return None
    data, result = response['data'], terminal['data'].get('result')
    if type(data) is not dict or type(result) is not dict:
        return None
    raw, audit = data.get('raw'), data.get('transport_audit')
    if type(raw) is not dict or type(audit) is not dict:
        return None
    if data.get('raw_sha256') != digest(raw) or data.get('audit_sha256') != digest(audit):
        return None
    if (result.get('status') != 'incomplete' or result.get('finish_reason') != 'tool_calls'
            or result.get('content') != '' or result.get('final_content_present') is not False):
        return None
    if (result.get('task_id') != task_id or result.get('kind') != kind or result.get('attempt') != attempt
            or result.get('request_sha256') != request_sha256
            or result.get('inconsistencies') != []
            or result.get('provider_identity') != 'unknown'
            or result.get('underlying_model_revision') != 'unknown'):
        return None
    # The single shared interpreter decides whether the recorded response is a
    # complete, trusted 2xx.  It re-checks framing, redaction, retries, redirects
    # and the request hash; a temporary/untrusted envelope is not this shape.
    evidence = request_settlement.response_evidence(
        raw, audit, result, response_sha256=data['raw_sha256'], audit_sha256=data['audit_sha256'])
    if evidence is None or evidence.get('temporary') is not False:
        return None
    try:
        body = parse_json(raw.get('body'))
    except (ValueError, TypeError):
        return None
    shape = response_shape(body)
    if shape is None:
        return None
    # Re-derive the normalized result from the same raw bytes; the durable
    # terminal must agree with it and must not add any identity inconsistency.
    expected = observe(raw)
    if type(expected) is not dict or expected.get('status') != 'incomplete':
        return None
    if any(expected.get(field) != result.get(field) for field in _COMPARED_RESULT_FIELDS):
        return None
    # Provider identity is only comparable when the response body actually
    # yielded a model name.  A complete response without that comparable
    # identity is not the reviewed shape and keeps the existing stop path.
    if request_settlement.comparable_identity(result) is None:
        return None
    if not _text(result.get('request_id'), 256):
        return None
    return dict(schema=SCHEMA, reason=REASON, shape=SHAPE, task_id=task_id, kind=kind,
                attempt=attempt, request_sha256=request_sha256,
                response_sha256=data['raw_sha256'], transport_audit_sha256=data['audit_sha256'],
                terminal_result_sha256=digest(result), response_event_sha256=response['sha256'],
                terminal_event_sha256=terminal['sha256'], request_id=result['request_id'],
                finish_reason='tool_calls', final_content='', final_content_present=False,
                function_calls=1, feedback=FEEDBACK)


def validate_evidence(value):
    """Rebuild exact rejection evidence or raise ``ValueError``.

    Used by the non-executing diagnostic tool and by the committed-event walker,
    so a forged event cannot smuggle any other field into a protocol record.
    """
    if type(value) is not dict or set(value) != set(EVIDENCE_FIELDS):
        raise ValueError('Native tool-call rejection evidence has an unexpected shape')
    if value.get('schema') != SCHEMA or value.get('reason') != REASON or value.get('shape') != SHAPE:
        raise ValueError('Native tool-call rejection evidence identity differs')
    if not _text(value.get('task_id'), 200) or value.get('kind') != 'agent':
        raise ValueError('Native tool-call rejection task identity differs')
    if type(value.get('attempt')) is not int or value['attempt'] < 1:
        raise ValueError('Native tool-call rejection attempt differs')
    for field in ('request_sha256', 'response_sha256', 'transport_audit_sha256',
                  'terminal_result_sha256', 'response_event_sha256', 'terminal_event_sha256'):
        if not _sha(value.get(field)):
            raise ValueError('Native tool-call rejection hash differs')
    if not _text(value.get('request_id'), 256):
        raise ValueError('Native tool-call rejection response identity differs')
    if value.get('finish_reason') != 'tool_calls':
        raise ValueError('Native tool-call rejection finish reason differs')
    if value.get('final_content') != '' or value.get('final_content_present') is not False:
        raise ValueError('Native tool-call rejection content differs')
    if type(value.get('function_calls')) is not int or value['function_calls'] != 1:
        raise ValueError('Native tool-call rejection call count differs')
    if value.get('feedback') != FEEDBACK:
        raise ValueError('Native tool-call rejection feedback differs')
    return parse_json(canonical(value))


def diagnostic(evidence, *, action_policy):
    """Nonexecuting diagnostic output for the existing protocol-rejection flow."""
    value = validate_evidence(evidence)
    return dict(valid=False, requested_tool_dispatched=False, validator_only=True,
                native_tool_call_rejected=True, m1_contract=action_policy,
                error_type='ActionProtocolError', error_category='invalid_model_output',
                error_code=REASON, error=ERROR_MESSAGE, feedback=FEEDBACK,
                next_decision=NEXT_DECISION, rejection=value)
