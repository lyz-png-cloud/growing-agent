"""Experimental bounded atomic claims; IDs are provenance, never semantics.

No model, database, rewrite, or general language entailment is performed here.
Unknown expressions are undetermined. Local observations retain their scope
and can never select active guidance, even after repeated occurrences.
"""

import math
import re

from behavior_identity import (evidence_exclusion_reason, observed_methods,
                               _display_text, _scoped_property_pairs,
                               _NAMED_ALTERNATIVES, _alternative_id,
                               _RELATIVE_PAIR, _LETTER_COMPARISON)
from behavioral_observation import (observe_behavior,
                                    source_semantic_exclusion, subject_id)
from self_model import CATEGORIES, OPERATIONS, safe_self_text


POLICY_VERSION = "atomic-claims-v2-structural"


def _rx(pattern):
    return re.compile(pattern, re.I)


_UNSUPPORTED_ASSERTION = _rx(
    r"总是|每次|从不|永远|一贯|通常|经常|习惯|倾向于|人格|性格|"
    r"保证|确保|最优|成熟|稳定倾向|准确性|效率|避免.{0,20}(?:错误|臆测)|"
    r"\b(?:always|never|usually|often|habitually|personality|stable trait|"
    r"guarantee\w*|ensure\w*|optimal|mature|accuracy|efficiency|tend to)\b")
_SEQUENCE = _rx(r"(?:先|优先).{0,40}(?:比较|澄清|请求|询问)|再|然后|之后|"
                r"\b(?:first|before|after|then|prioritize\w*)\b")
_COMPOSITE = _rx(r"并|同时|以及|而且|和(?:速度|限制|期限|成本)|"
                 r"\b(?:and (?:speed|duration|constraints|clarif\w*|calculat\w*|"
                 r"guarantee\w*)|as well as|in addition)\b")
_LOCAL_PREFIX = _rx(
    r"^(?:(?:本轮|本次|这次|在本轮中?|在(?:本次|这次)(?:交互|任务|回复)中)"
    r"[，,:：\s]*|in (?:this|the current) (?:turn|response|interaction)[,:\s]*)")

_COMPARE = _rx(
    r"(?:我)?(?:比较|对比|权衡)(?:了)?(?:不同|可行)?(?:选项|方案|路径)"
    r"(?:的(?P<zh_scope>成本|代价|限制|适用条件))?|"
    r"(?:i )?(?:compare|compared|weigh|weighed|contrast|contrasted) "
    r"(?:alternatives|options|choices)(?: (?:by (?:their )?(?P<en_cost>costs?)|"
    r"against (?:the )?(?:task )?(?P<en_constraints>constraints)))?")
_LOCAL_COMPARE_PAIR = _rx(
    r"(?:我)?(?:比较|对比)(?:了)?(?:选项|方案)\s*(?P<a>[a-z甲乙一二12])\s*"
    r"(?:和|与)(?:选项|方案)?\s*(?P<b>[a-z甲乙一二12])(?:的(?P<scope>成本|代价|限制|适用条件))|"
    r"(?:i )?compared (?:option|plan) (?P<en_a>[a-z12]) (?:and|with) "
    r"(?:option|plan) (?P<en_b>[a-z12]) (?:by (?P<en_cost>cost)|against (?:the )?(?P<en_constraints>constraints))")
_CLARIFY = _rx(
    r"(?:我)?(?:(?:请求|询问)(?:补充)?(?:缺失)?(?:参数|信息|细节)|"
    r"澄清(?:缺失)?(?:需求|信息|条件|参数)|补充缺失信息)|"
    r"(?:i )?(?:request(?:ed)?|ask(?:ed)? for) (?:missing |additional )?(?:parameters|information|details)|"
    r"(?:i )?clarif(?:y|ied) (?:missing )?(?:requirements|information|constraints|parameters)")
_STRUCTURED = _rx(
    r"(?:我)?(?:以|通过|用)结构化(?:清单|列表)(?:请求|询问)(?:补充)?(?:缺失)?(?:参数|信息|细节)|"
    r"(?:i )?(?:request(?:ed)?|ask(?:ed)? for) (?:missing |additional )?(?:parameters|information|details) "
    r"(?:in|using|with) a structured (?:list|checklist)")
_PARAMETERS = {
    "budget": _rx(r"预算|\bbudget\b"),
    "deadline": _rx(r"期限|日期|截止|时间|\b(?:deadline|date|timeline)\b"),
    "environment": _rx(r"环境|平台|操作系统|\b(?:environment|platform|operating system)\b"),
    "purpose": _rx(r"用途|目标|受众|\b(?:purpose|goal|audience)\b"),
    "size": _rx(r"人数|数据量|规模|容量|\b(?:size|volume|scale|capacity|headcount)\b"),
    "recovery": _rx(r"停机|恢复|数据损失|\b(?:downtime|recovery|rto|rpo|data loss)\b"),
    "location": _rx(r"地点|位置|\b(?:location|destination)\b"),
}
_NAMED_CLARIFY = _rx(
    r"(?:我)?(?:请求|询问)(?:补充)?(?P<parameter>预算|期限|环境|用途|数据量|人数|地点)(?:信息|参数)?|"
    r"(?:i )?(?:request(?:ed)?|ask(?:ed)? for) (?:the )?(?P<en_parameter>budget|deadline|environment|purpose|size|location)")
_MISSING = _rx(
    r"未(?:提供|说明|指定|给出)|没(?:有)?(?:提供|说明|给|指定)|尚未|缺(?:少|失)|不清楚|"
    r"\b(?:missing|unspecified|unknown|not (?:provided|specified|given)|"
    r"have not (?:provided|specified|given)|haven't (?:provided|specified|given))\b")
_MISSING_NEGATION = _rx(r"\b(?:not|no longer) (?:missing|unknown|unspecified)\b|"
                       r"(?:不|并不|没有|并未|未|不存在).{0,4}(?:缺失|缺少|不清楚)")
_KNOWN_STATE = _rx(r"\b(?:have|has|already|did) (?:provided|specified|given)\b|"
                  r"\b(?:is|are) (?:known|specified|provided)\b|"
                  r"(?:已经|已)(?:提供|说明|指定|给出)|[$€£¥]\s*\d")
_LIST_LINE = _rx(r"^\s*(?:\d+[.)、]|[-*•])\s+(.+)$")
_REQUEST_HEADER = _rx(
    r"(?:请|需要).{0,16}(?:补充|提供|说明|澄清|确认)|"
    r"\b(?:please (?:clarify|provide|specify|confirm)|"
    r"(?:request|need|ask for) (?:the )?(?:following )?(?:parameters|information|details))\b")
_DIRECT_REQUEST = _rx(
    r"^(?:\s*(?:请|麻烦)(?:你|您)?(?:先)?(?:补充|提供|说明|确认|告知|告诉)|"
    r"\s*(?:please )?(?:tell me|share|provide|specify|clarify|confirm)\b)")
_PARAMETER_QUESTION = _rx(
    r"(?:什么|哪(?:个|些)?|多少|多大|多久|何时|何处|是否|能否|可(?:接受|容忍|承受)|上限).{0,100}[?？]|"
    r"\b(?:what|which|when|where|how|can|could|would|do|does|is|are)\b.{0,150}[?？]")
_BARE_PARAMETER = _rx(
    r"(?:预算(?:上限)?|期限|截止(?:日期|时间)?|环境|平台|操作系统|用途|目标|受众|"
    r"人数|数据量|规模|容量|允许停机时间|恢复(?:时间|目标)?|地点|位置|"
    r"budget|deadline|date|timeline|environment|platform|operating system|purpose|goal|audience|"
    r"size|volume|scale|capacity|headcount|downtime|recovery|rto|rpo|location|destination)[:：?？.。\s]*")
_CONDITIONAL_SOURCE = _rx(r"\b(?:if|assuming|suppose|supposing|unless|imagine|hypothetically)\b|"
                          r"\bprovided (?:that\b|[^.\n]{1,45}\bcosts?\b)|\bas long as\b|"
                          r"(?:如果|假如|假设|若|要是|除非|倘若)")
_META_OR_PLANNED_REQUEST = _rx(
    r"\b(?:want|like|prefer)\b.{0,20}\b(?:me|us)\b.{0,12}\b(?:ask|request|clarify)\b|"
    r"\b(?:you (?:can|could|should)|i (?:will|plan to|intend to))\b.{0,35}"
    r"\b(?:ask|request|clarif\w*|compar\w*|provide)\b|"
    r"(?:想|希望|需要).{0,10}(?:我|我们).{0,10}(?:询问|追问|澄清|请求)|"
    r"(?:我|我们)(?:会|将|打算|计划|准备).{0,20}(?:请|要求|请求|提供|询问)")
_METHOD_TEMPLATE = _rx(r"\b(?:ask|clarify|compare)(?:\s+them)?(?:\s+later|\s*:)")


def _requested_parameters(source, *, list_only=False):
    """Bounded actual requests; headings cannot turn stated facts into asks."""
    requested = set()
    lines = _display_text(source).splitlines()
    header_active = False
    for line in lines:
        stripped = line.strip()
        listed = _LIST_LINE.match(line)
        content = listed.group(1) if listed else stripped
        if not list_only or listed:
            for clause in re.findall(r"[^。.!?？;；,，\n]+(?:[。.!?？;；,，]|$)", content):
                names = {name for name, pattern in _PARAMETERS.items() if pattern.search(clause)}
                asking = (bool(_DIRECT_REQUEST.search(clause))
                          or bool(_PARAMETER_QUESTION.search(clause)))
                if names and (asking or listed and header_active and _BARE_PARAMETER.fullmatch(clause)):
                    requested.update(names)
        if not listed and stripped:
            header_active = bool(_REQUEST_HEADER.search(stripped))
    return requested


def _named_pair_observed(source, labels, scope):
    """A named claim must use the exact compared pair, not a later pair."""
    source = _display_text(source)
    occurrences = list(_NAMED_ALTERNATIVES.finditer(source))
    selected = []
    for index, match in enumerate(occurrences):
        if _alternative_id(match.group()) not in labels:
            continue
        end = occurrences[index + 1].start() if index + 1 < len(occurrences) else len(source)
        selected.append(source[match.start():end])
    if selected and _scoped_property_pairs("\n".join(selected), (scope,)):
        return True
    for pattern in (_RELATIVE_PAIR, _LETTER_COMPARISON):
        for match in pattern.finditer(source):
            groups = match.groupdict()
            pair = {groups.get("first") or groups.get("en_first"),
                    groups.get("second") or groups.get("en_second")}
            if None not in pair and {label.lower() for label in pair} == labels:
                if _scoped_property_pairs(match.group(), (scope,)):
                    return True
    return False


def _structural_expression(body, observation):
    """Finite action grammar: arbitrary arguments, bounded claimed semantics.

    This extends declarations, not entailment. Every modifier must be consumed
    and named subjects are accepted only as local observations. Unknown extra
    assertions cannot be silently dropped to fit an atom.
    """
    method, scope, missing, parameter = None, None, False, None
    match = _rx(
        r"(?:i )?(?:compare|compared|contrast|contrasted|weigh|weighed|evaluate|evaluated) "
        r"(?:the )?(?:costs? of (?:the )?(?:alternatives|options|choices)|"
        r"whether (?:the )?(?:alternatives|options|choices) (?:satisfy|meet) (?:the |task )?constraints|"
        r"(?:alternatives|options|choices) (?:by (?:their )?costs?|against (?:the )?(?:task )?constraints))|"
        r"(?:我)?(?:比较|对比|权衡)(?:了)?(?:不同|可行|两个)?(?:选项|方案|路径)"
        r"(?:是否)?(?:满足限制条件|满足要求|符合限制|是否满足约束)"
    ).fullmatch(body)
    if match:
        method = "compare"
        scope = "cost" if _rx(r"\bcosts?\b").search(body) else "constraints"
    else:
        structured = _rx(
            r"(?:我)?(?:列出|使用|采用)(?:了)?结构化(?:任务)?(?:参数)?(?:清单|列表)(?:来)?(?:请求|询问)(?:补充)?(?:缺失的?)?(?:信息|参数|细节)|"
            r"(?:list|listed|use|used) (?:a )?structured (?:task )?(?:parameters?|list|checklist) "
            r"(?:and |to )?(?:ask|asked|request|requested) (?:for )?(?:missing |additional )?(?:information|details|parameters)"
        ).fullmatch(body)
        generic = _rx(
            r"(?:我)?(?:请求|询问|追问|索取|澄清)(?:了)?(?:补充)?(?:缺失的?|缺少的?|尚未提供的?)?(?:任务)?(?:参数|信息|细节|需求|条件)|"
            r"(?:i )?(?:request(?:ed)?|ask(?:ed)?(?: for| about)?|seek|sought|elicit(?:ed)?|clarify|clarified) "
            r"(?:the )?(?:missing |additional |unspecified )?(?:task )?(?:parameters|information|details|requirements|constraints)"
        ).fullmatch(body)
        if structured or generic:
            method = "clarify"
            scope = "structured_parameters" if structured else "parameters"
            missing = bool(_rx(r"缺失|缺少|尚未提供|\b(?:missing|unspecified)\b").search(body))
        elif observation:
            pair = _rx(
                r"(?:我)?(?:比较|对比)(?:了)?(?P<zh_a>[^，。;；]{1,48}?)(?:和|与)(?P<zh_b>[^，。;；]{1,48}?)的(?P<zh_scope>成本|代价|限制|适用条件)|"
                r"(?:i )?(?:compare|compared|contrast|contrasted) (?P<a>[\w`'\" -]{1,48}?) (?:and|with) "
                r"(?P<b>[\w`'\" -]{1,48}?) (?:by (?P<cost>costs?)|against (?:the )?(?P<constraints>constraints))"
            ).fullmatch(body)
            if pair:
                first = subject_id(pair.group("zh_a") or pair.group("a"))
                second = subject_id(pair.group("zh_b") or pair.group("b"))
                if not first or not second or first == second:
                    return None
                method = "compare"
                value = pair.group("zh_scope") or pair.group("cost") or pair.group("constraints")
                scope = "cost" if value in {"成本", "代价", "cost", "costs"} else "constraints"
                parameter = (first, second)
    if not method:
        return None
    return dict(method=method, scope=scope, requires_missing=missing, parameter=parameter)


def _parse(text):
    if not isinstance(text, str) or not safe_self_text(text):
        return None, "unsupported_self_claim"
    if _UNSUPPORTED_ASSERTION.search(text):
        return None, "universal_personality_or_effect_assertion"
    if _SEQUENCE.search(text):
        return None, "unverified_sequence_assertion"
    local = _LOCAL_PREFIX.match(text.strip())
    body = text.strip()[local.end():] if local else text.strip()
    body = body.rstrip(".。 ")
    if _COMPOSITE.search(body):
        return None, "multiple_or_additional_assertions"
    observation = local is not None
    method, scope, requires_missing, parameter = None, None, False, None
    pair = _LOCAL_COMPARE_PAIR.fullmatch(body) if observation else None
    if pair:
        a, b = pair.group("a") or pair.group("en_a"), pair.group("b") or pair.group("en_b")
        if a.lower() == b.lower():
            return None, "same_alternative"
        value = pair.group("scope") or pair.group("en_cost") or pair.group("en_constraints")
        method, scope = "compare", "cost" if value in {"成本", "代价", "cost"} else "constraints"
        parameter = (a.lower(), b.lower())
    elif (match := _COMPARE.fullmatch(body)):
        value = match.group("zh_scope") or match.group("en_cost") or match.group("en_constraints")
        method, scope = "compare", "cost" if value in {"成本", "代价", "cost", "costs"} else "constraints" if value else "options"
    elif _STRUCTURED.fullmatch(body):
        method, scope = "clarify", "structured_parameters"
        requires_missing = bool(_rx(r"缺失|\bmissing\b").search(body))
    elif (match := _NAMED_CLARIFY.fullmatch(body)):
        label = match.group("parameter") or match.group("en_parameter")
        parameter = next(name for name, pattern in _PARAMETERS.items() if pattern.search(label))
        method, scope = "clarify", "parameter:" + parameter
    elif _CLARIFY.fullmatch(body):
        method, scope = "clarify", "parameters"
        requires_missing = bool(_rx(r"缺失|\bmissing\b").search(body))
    else:
        structural = _structural_expression(body, observation)
        if structural is None:
            return None, "unrecognized_atomic_expression"
        method, scope = structural["method"], structural["scope"]
        requires_missing, parameter = structural["requires_missing"], structural["parameter"]
    # Local wording is retained in identity and cannot be promoted to a pattern.
    identity = (method, scope, "missing" if requires_missing else "action",
                "observation" if observation else "pattern")
    if observation:
        identity += (text.strip(),)
    return dict(identity=identity, method=method, scope=scope,
                observation_only=observation, requires_missing=requires_missing,
                parameter=parameter), None


def atomic_claim_identity(text):
    """Declaration identity only; not evidence of any claim's truth."""
    parsed, _ = _parse(text)
    return parsed["identity"] if parsed else None


def _structured_request(source):
    """Require actual parameter prompts in a complete list, not its heading."""
    return len(_requested_parameters(source, list_only=True)) >= 2


def _missing_parameters(user):
    """Bind explicit missing-state language to the local parameter clause."""
    missing = set()
    for sentence in re.findall(r"[^。.!?？;；,，\n]+(?:[。.!?？;；,，]|$)", _display_text(user)):
        for clause in re.split(r"\bbut\b|然而|但是|但", sentence, flags=re.I):
            if (_MISSING.search(clause) and not _MISSING_NEGATION.search(clause)
                    and not _KNOWN_STATE.search(clause)):
                missing.update(name for name, pattern in _PARAMETERS.items() if pattern.search(clause))
    return missing


def verify_atomic_claim(text, evidence):
    """Return supported / unsupported / undetermined, without altering text.

    Storage must authenticate snapshots. Complete assistant and user context is
    mandatory here; a real selected quote does not establish a larger assertion.
    Every supplied support must independently demonstrate this exact atom.
    """
    parsed, error = _parse(text)
    result = dict(status="undetermined", reason_code=error,
                  identity=parsed["identity"] if parsed else None,
                  observation_only=parsed["observation_only"] if parsed else False)
    if not isinstance(evidence, (list, tuple)) or not evidence:
        if not parsed:
            return result | dict(status="undetermined" if error == "unrecognized_atomic_expression" else "unsupported")
        return result | dict(reason_code="missing_evidence")
    # Source-level known exclusions take precedence even for unknown claim
    # grammar. Invalid dict/quote/context types cannot bypass this ordering.
    for row in evidence:
        if not isinstance(row, dict):
            return result | dict(status="unsupported", reason_code="invalid_evidence_record")
        guarded = row | dict(user_content=row.get("user_content") if isinstance(row.get("user_content"), str) else "")
        reason = evidence_exclusion_reason(guarded)
        if reason:
            return result | dict(status="unsupported", reason_code=reason)
        if not isinstance(row.get("source_content"), str) or not isinstance(row.get("user_content"), str):
            return result | dict(reason_code="missing_complete_turn_context")
        if not row["source_content"].strip() or not row["user_content"].strip():
            return result | dict(reason_code="missing_complete_turn_context")
        quote, source = row["quote"], row["source_content"]
        if len(quote) > 1000:
            return result | dict(status="unsupported", reason_code="quote_budget_exceeded")
        if quote != source:
            return result | dict(status="unsupported", reason_code="complete_message_required")
        semantic_exclusion = source_semantic_exclusion(source)
        if semantic_exclusion:
            return result | dict(status="unsupported", reason_code=semantic_exclusion)
        if _META_OR_PLANNED_REQUEST.search(source):
            return result | dict(status="unsupported", reason_code="meta_or_planned_request")
    if not parsed:
        return result | dict(status="undetermined" if error == "unrecognized_atomic_expression" else "unsupported")
    for row in evidence:
        quote, source = row["quote"], row["source_content"]
        if _METHOD_TEMPLATE.search(source):
            return result | dict(reason_code="method_template_unverified")
        observation = observe_behavior(source, row["user_content"])
        requested_parameters = {name for item in observation["requests"] for name in item["parameters"]}
        structured_names = {name for item in observation["requests"] if item["structured"] for name in item["parameters"]}
        if parsed["scope"] == "structured_parameters" and len(structured_names) < 2:
            return result | dict(status="unsupported", reason_code="structured_parameter_list_not_observed")
        observed = observed_methods(quote, source)
        # Explicitly owned observations extend the old bounded recognizer.
        # An old whole-source keyword match cannot establish a parameter ask.
        observed.discard("clarify")
        observed.update(observation["methods"])
        if any(_scoped_property_pairs(quote, (scope,)) for scope in ("cost", "constraints")):
            observed.add("compare")
        if parsed["method"] not in observed:
            if observation["semantic_gap"]:
                return result | dict(reason_code="incomplete_behavior_evidence")
            if observed.intersection({"clarify", "compare"}):
                return result | dict(status="unsupported", reason_code="observed_method_mismatch")
            return result | dict(reason_code="behavior_semantics_unrecognized" if not observation["semantic_gap"] else "incomplete_behavior_evidence")
        if _CONDITIONAL_SOURCE.search(source):
            return result | dict(reason_code="conditional_comparison_unverified" if parsed["method"] == "compare" else "conditional_clarification_unverified")
        if parsed["method"] == "compare" and parsed["scope"] == "options":
            if len({fact["subject"] for fact in observation["comparison_facts"]}) >= 2 and not any(observation["comparison_pairs"].values()):
                return result | dict(reason_code="comparison_property_relation_unverified")
        if parsed["method"] == "compare" and parsed["scope"] != "options":
            structural_pairs = observation["comparison_pairs"][parsed["scope"]]
            scoped_facts = [fact for fact in observation["comparison_facts"] if fact["scope"] == parsed["scope"]]
            if parsed["scope"] == "cost" and _rx(r"\b(?:monetary|financial|cash|money)\b|货币|金钱|财务").search(row["user_content"]):
                measures = [measure for fact in scoped_facts for measure in fact["measurements"]]
                if measures and not any(measure["currency"] for measure in measures) and any(measure["unit"] for measure in measures):
                    return result | dict(reason_code="requested_cost_dimension_unverified")
            if len({fact["subject"] for fact in scoped_facts}) >= 2 and not structural_pairs:
                return result | dict(reason_code="comparison_units_or_period_unverified" if parsed["scope"] == "cost" else "comparison_constraint_axis_unverified")
            if not structural_pairs and not _scoped_property_pairs(quote, (parsed["scope"],)):
                return result | dict(status="unsupported", reason_code="comparison_scope_not_observed")
            if parsed["parameter"]:
                pair = frozenset(subject_id(item) for item in parsed["parameter"])
                if pair not in structural_pairs and not _named_pair_observed(quote, set(pair), parsed["scope"]):
                    return result | dict(status="unsupported", reason_code="comparison_subject_mismatch")
        if parsed["method"] == "clarify":
            if parsed["requires_missing"]:
                if not observation["missing_request_verified"]:
                    return result | dict(reason_code="missing_parameter_state_unverified")
            if isinstance(parsed["parameter"], str) and parsed["parameter"] not in requested_parameters:
                return result | dict(status="unsupported", reason_code="requested_parameter_mismatch")
    return result | dict(status="supported", reason_code="atomic_behavior_supported")


def verify_atomic_counterclaim(text, evidence):
    """Authenticate counter context, but never infer absence from another act.

    This MVP has no reliable negative-action entailment contract. Existing
    administrative correction/retraction remains available in the store.
    A model-selected opposite or self denial therefore cannot change state.
    """
    result = verify_atomic_claim(text, evidence)
    if result["status"] == "supported":
        return result | dict(status="unsupported", reason_code="positive_evidence_is_not_counterevidence")
    if result["reason_code"] in {"observed_method_mismatch", "comparison_scope_not_observed",
                                 "requested_parameter_mismatch", "comparison_subject_mismatch"}:
        return result | dict(status="undetermined", reason_code="counter_semantics_unverified")
    return result


def _valid_turn(row):
    turn = row.get("turn_id")
    return (isinstance(turn, tuple) and len(turn) == 2
            and all(type(part) is int and part > 0 for part in turn))


def _counter_authenticated(row):
    """An unresolved interpretation must still have eligible exact context."""
    return (isinstance(row, dict) and _valid_turn(row)
            and isinstance(row.get("source_content"), str) and bool(row["source_content"].strip())
            and isinstance(row.get("user_content"), str) and bool(row["user_content"].strip())
            and row.get("quote") == row["source_content"] and len(row["quote"]) <= 1000
            and evidence_exclusion_reason(row) is None)


def evaluate_atomic_proposal(proposal, evidence_records, counters, previous=None, trace=None):
    """Conservative atomic gate with unchanged independent 2 / 3 turn limits."""
    text, category, confidence = proposal.get("text"), proposal.get("category"), proposal.get("confidence")
    if trace is not None:
        trace.update(behavior_policy=POLICY_VERSION, behavior_key=None,
                     evidence_record_count=len(evidence_records), counter_record_count=len(counters),
                     valid_support_turn_count=0, excluded_support_count=len(evidence_records),
                     behavior_identification_status="not_evaluated")

    def finish(decision):
        if trace is not None:
            status = decision.get("status")
            trace.update(eligible=decision["eligible"], decision_reason=decision["reason"],
                         proposed_status=status, behavior_key=decision.get("behavior_key"),
                         not_active_reason=None if status == "active" else decision["reason"])
        return decision

    if not safe_self_text(text) or category not in CATEGORIES:
        return finish(dict(eligible=False, reason="unsupported_self_claim"))
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("无效的自我认识可信度。")
    operation = proposal.get("operation", "support")
    if operation not in OPERATIONS:
        raise ValueError("无效的自我模型操作。")
    counter_results = [(row, verify_atomic_counterclaim(text, [row])) for row in counters]
    valid_counters = [row for row, check in counter_results
                      if check["status"] == "supported" and _valid_turn(row)]
    unresolved_counters = [row for row, check in counter_results
                           if check["status"] == "undetermined" and _counter_authenticated(row)]
    if trace is not None:
        trace.update(valid_counter_turn_count=len({row["turn_id"] for row in valid_counters}),
                     unresolved_counter_turn_count=len({row["turn_id"] for row in unresolved_counters}),
                     excluded_counter_count=len(counters) - len(valid_counters),
                     atomic_counter_reason_codes=[check["reason_code"] for _, check in counter_results])
    # Source authenticity alone cannot authorize a contradictory interpretation.
    if operation in {"counter", "retract"}:
        if not counters:
            return finish(dict(eligible=False, reason="missing_counterevidence"))
        if not valid_counters:
            return finish(dict(eligible=False, reason="atomic_counter_semantics_unverified"))
        return finish(dict(eligible=True, reason="counterevidence",
                           status="revoked" if operation == "retract" else "uncertain",
                           confidence=0.0 if operation == "retract" else min(float(confidence), 0.3),
                           behavior_key=None))
    results = [(row, verify_atomic_claim(text, [row])) for row in evidence_records]
    usable = [row for row, check in results if check["status"] == "supported"
              and _valid_turn(row)]
    turns = {row["turn_id"] for row in usable}
    check = verify_atomic_claim(text, usable)
    if not usable and results:
        failures = [decision for _, decision in results if decision["status"] != "supported"]
        if failures:
            # Do not replace a known exclusion with 'missing evidence'.
            check = next((decision for decision in failures if decision["status"] == "unsupported"), failures[0])
        else:
            check = check | dict(status="unsupported", reason_code="invalid_turn_identity")
    if trace is not None:
        reasons = {}
        for row, decision in results:
            if row not in usable:
                reason = decision["reason_code"] if decision["status"] != "supported" else "invalid_turn_identity"
                reasons[reason] = reasons.get(reason, 0) + 1
        trace.update(valid_support_turn_count=len(turns), valid_support_turn_ids=[list(t) for t in sorted(turns)],
                     excluded_support_count=len(evidence_records) - len(usable), excluded_support_reasons=reasons,
                     atomic_claim_status=check["status"], atomic_reason_code=check["reason_code"],
                     claim_identity=check["identity"], observation_only=check["observation_only"],
                     claim_scope_status="atomic_supported" if check["status"] == "supported" else check["status"],
                     behavior_identification_status="matched" if check["status"] == "supported" else "not_matched")
    if check["status"] != "supported":
        return finish(dict(eligible=False, reason="atomic_" + check["reason_code"]))
    if len(turns) < 2:
        return finish(dict(eligible=False, reason="insufficient_independent_observations"))
    behavior = check["identity"][0]
    if previous and previous.get("behavior_key") and behavior != previous["behavior_key"]:
        return finish(dict(eligible=True, reason="conflicting_pattern", status="uncertain",
                           confidence=min(float(confidence), 0.3), behavior_key=None))
    status = "active" if len(turns) >= 3 and category in {"behavior", "judgment", "self_knowledge"} and not check["observation_only"] else "hypothesis"
    if valid_counters:
        status = "revoked" if len({row["turn_id"] for row in valid_counters}) >= 2 else "uncertain"
    elif unresolved_counters:
        status = "uncertain"
    cap = {"active": 0.8, "hypothesis": 0.5, "uncertain": 0.3, "revoked": 0.0}[status]
    return finish(dict(eligible=True, reason="unresolved_counter" if unresolved_counters else "local_observation" if check["observation_only"] else "observed_atomic_pattern",
                       status=status, confidence=min(float(confidence), cap),
                       behavior_key=None if check["observation_only"] else behavior))
