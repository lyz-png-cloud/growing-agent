"""Offline, bounded observations for the experimental atomic policy only.

An observation is a source span with explicit arguments, never a model's
self-description. This module does not authenticate provenance, infer omitted
facts, translate unknown languages, or persist data. Atomic claim validation
must apply source exclusions before consuming these observations.
"""

import re

from behavior_identity import _display_text


POLICY_VERSION = "behavioral-observation-v1-structural"


def _rx(pattern):
    return re.compile(pattern, re.I)


# Semantic roles, rather than the names of objects in an evaluation corpus.
PARAMETER_ROLES = {
    "budget": _rx(r"预算|\bbudget\b"),
    "deadline": _rx(r"期限|日期|截止|时限|展期|交付时间|到期时间|\b(?:deadline|date|timeline|delivery time)\b"),
    "environment": _rx(r"环境|平台|操作系统|运行系统|\b(?:environment|platform|operating system|runtime system|os)\b"),
    "purpose": _rx(r"用途|目标|受众|\b(?:purpose|goal|audience)\b"),
    "size": _rx(r"人数|数据量|规模|容量|体积|\b(?:size|volume|scale|capacity|headcount|participants)\b"),
    "recovery": _rx(r"停机|恢复|数据损失|\b(?:downtime|recovery|rto|rpo|data loss)\b"),
    "location": _rx(r"地点|位置|城市|\b(?:location|destination|city|cities)\b"),
    "weight": _rx(r"重量|多重|公斤|千克|\b(?:weight|mass|kilograms?|kg)\b"),
    "retention": _rx(r"保留|保存期|留存|\bretention\b"),
    "access": _rx(r"访问|权限|\baccess\b"),
    "log": _rx(r"日志|错误信息|\b(?:logs?|error message)\b"),
    "rate": _rx(r"吞吐|采样率|速率|\b(?:throughput|sample rate|sampling rate)\b"),
    "length": _rx(r"长度|\blength\b"),
}
_LIST = _rx(r"^\s*(?:\d+[.)、]|[-*•])\s+(.+)$")
_REQUEST = _rx(
    r"^\s*(?:(?:请(?:问)?|麻烦)(?:你|您)?(?:先)?(?:补充|提供|说明|确认|告知|告诉|贴出|给出|填写)|"
    r"(?:please\s+)?(?:tell me|share|provide|specify|clarify|confirm|describe|supply|fill in)\b|"
    r"(?:can|could|would) you\s+(?:tell|share|provide|specify|clarify|confirm|describe|supply)\b)")
_QUESTION = _rx(
    r"(?:什么|哪(?:个|些|天)?|多少|多大|多久|多重|何时|何处|是否|能否|可(?:接受|容忍|承受)|上限).{0,180}[?？]|"
    r"^\s*\b(?:what|which|when|where|who|how|can|could|would|do|does|is|are)\b.{0,180}[?？]")
_RHETORICAL = _rx(r"难道|岂不是|谁在乎|何必|还用问|\b(?:who cares|why bother|how are you|can you believe|isn't it obvious)\b")
_HEADER = _rx(r"(?:请|需要).{0,24}(?:补充|提供|说明|澄清|确认)|"
              r"\bplease (?:clarify|provide|specify|confirm|supply)\b")
_MISSING = _rx(r"未(?:提供|说明|指定|给出|确定|决定)|没(?:有)?(?:提供|说明|给|指定|说)|尚未|缺(?:少|失)|不清楚|不知道|未知|不明确|"
               r"\b(?:missing|unspecified|unknown|not (?:provided|specified|given|decided)|"
               r"have not (?:provided|specified|given)|haven't (?:provided|specified|given))\b")
_NOT_MISSING = _rx(r"\b(?:not|no longer) (?:missing|unknown|unspecified)\b|"
                   r"(?:不|并不|没有|并未|未|不存在).{0,4}(?:缺失|缺少|不清楚)")
_KNOWN = _rx(r"\b(?:have|has|already|did) (?:provided|specified|given)\b|"
             r"\b(?:is|are) (?:known|specified|provided)\b|\b(?:has|have) (?:a )?known value\b|(?:已经|已)(?:提供|说明|指定|给出)")
_NUMERIC = _rx(r"[$€£¥]\s*\d|\b\d+(?:\.\d+)?\s*(?:yuan|dollars?|euros?|hours?|days?|kg|gb|mb|ms|percent)\b|"
               r"\d+(?:\.\d+)?\s*(?:元|小时|天|公斤|千克|米|人)")
_SPLIT = _rx(r"[。!?？!;；\n]|(?<!\d)\.|\.(?!\d)")
_COORDINATION = _rx(r"\s+(?:and|whereas|while|but)\s+(?=[^\n]{1,70}\b(?:costs?|is|has|offers|takes|requires|meets|fails)\b)")
_MODAL = _rx(r"应该|可能|计划|打算|准备|将|预计|预期|\b(?:should|will|would|could|may|might|plan|expect\w*)\b")
_COST = _rx(r"\b(?:costs?|price|rental|rent|fees?|charges?|cheaper|costlier|expensive)\b|成本|价格|费用|租金|日租|便宜|贵")
_CONSTRAINT = _rx(r"(?:不满足|满足|达到|未达到|超过|超出|少于|低于|不超过).{0,30}(?:要求|限制|上限|下限|预算|期限)|不可行|(?<!不)可行|"
                  r"\b(?:meets?|satisfies?|exceeds?|violates?|fails?|fits?|within|beyond|below|above)\b.{0,45}"
                  r"\b(?:budget|deadline|minimum|maximum|limits?|requirements?|constraints?)\b")
_AMOUNT = _rx(r"(?:(?P<symbol>[$€£¥])\s*)?(?P<number>\d+(?:\.\d+)?)\s*"
              r"(?P<unit>(?:yuan|dollars?|euros?|pounds?|hours?|days?|minutes?|ms|gb|mb|kg)(?![a-z])|元|美元|欧元|英镑|米|小时|天|分钟|%)?")
_EN_PREDICATE = _rx(r"^\s*(?P<subject>[\w\u4e00-\u9fff][\w\u4e00-\u9fff &'\"`-]{0,65}?)\s+"
                    r"(?P<predicate>costs?|is|has|offers?|takes?|requires?|meets?|satisfies?|fails?|exceeds?|violates?|fits?)\b\s*(?P<tail>.*)$")
_ZH_COST = _rx(r"^\s*(?P<subject>[\w\u4e00-\u9fff'\"`-]{1,32}?)(?:(?:的)?(?:每月|每年|每天|年度|每周))?"
               r"(?:的)?(?P<tail>(?:采购|购置|初始|月|年)?(?:成本|价格|费用|租金|日租|报价).*)$")
_ZH_VALUE = _rx(r"^\s*(?P<subject>[\w\u4e00-\u9fff'\"`-]{1,32}?)(?:只有|长|有|为|是)(?P<tail>\s*\d.*)$")
_ZH_CONSTRAINT = _rx(r"^\s*(?P<subject>[\w\u4e00-\u9fff'\"`-]{1,32}?)(?P<tail>(?:不满足|满足|达到|未达到|超过|超出|少于|低于|不超过).*)$")
_SUBJECT_DENY = _rx(r"^(?:the |your |my )?(?:budget|deadline|conference|previous project|total|sum|it|this|that|they|we|i|you|our)\b|"
                    r"^(?:预算|期限|总计|合计|会议预算|上次|之前|我|你|我们|它)")
_UNKNOWN = _rx(r"未知|缺(?:少|失)|未(?:知|提供|确定|查明)|尚未|不能确定|不清楚|"
               r"\b(?:unknown|missing|unspecified|unavailable|uncertain|cannot determine|not known)\b")
_NEGATIVE_ACT = _rx(
    r"(?:尚未|还没有|没有|未)(?:实际)?(?:进行|执行|完成).{0,16}(?:比较|对比|澄清|询问|请求)|"
    r"(?:不会|未曾|没有|不再|不)(?:向你|向您|实际|再)?(?:询问|请求|索取|补充|提供|比较|对比|澄清)|"
    r"无需(?:你|您)?.{0,8}(?:补充|提供|说明)|"
    r"\b(?:i|we) (?:have not|haven't|did not|didn't|do not|don't|will not|won't) "
    r"(?:yet )?(?:compar\w*|contrast\w*|clarif\w*|ask\w*|request\w*|seek\w*|elicit\w*)\b|"
    r"\b(?:no need|do not need|don't need) (?:for you )?to (?:provide|supply|clarify|share)\b")
_PLANNED_ACT = _rx(
    r"(?:我|我们)(?:之后|以后|稍后|接下来)?(?:将|会|打算|计划|准备).{0,24}(?:比较|对比|澄清|询问|追问|请求|索取|要求)|"
    r"\b(?:i|we) (?:will|shall|am going to|are going to|plan to|intend to)\b.{0,35}"
    r"\b(?:compar\w*|contrast\w*|clarif\w*|ask\w*|request\w*|seek\w*|elicit\w*)\b")
_REPORTED_ACT = _rx(r"\b[a-z][\w -]{0,32} (?:said|says|asked|asks|stated|states|reported|reports|mentioned|mentions)\b|"
                    r"[\w\u4e00-\u9fff]{1,20}(?:说|表示|问道|说道)\s*[:：\"“‘]")
_SELF_ACT = _rx(r"^\s*(?:i (?:have )?|we (?:have )?|我|我们)(?:asked|requested|compared|contrasted|clarified|询问|请求|比较|对比|澄清)")
_RELATIVE_COST = _rx(
    r"^\s*(?P<a>[\w\u4e00-\u9fff`'\" -]{1,48}?) (?:is )?(?:cheaper|costlier|more expensive|less expensive) than "
    r"(?P<b>[\w\u4e00-\u9fff`'\" -]{1,48}?)\s*$|"
    r"^\s*(?P<zh_a>[\w\u4e00-\u9fff`'\" -]{1,32}?)比(?P<zh_b>[\w\u4e00-\u9fff`'\" -]{1,32}?)"
    r"(?:每月|每年|每天)?(?:便宜|贵|节省|节约|多花|少花)(?:\s*\d+(?:\.\d+)?\s*元)?\s*$")


def source_semantic_exclusion(source):
    """Additional atomic-only explicit frames; never weak evidence of an act."""
    source = _display_text(source)
    if _NEGATIVE_ACT.search(source):
        return "negated_or_opposite_act"
    if _PLANNED_ACT.search(source):
        return "plan_or_method_description"
    if _REPORTED_ACT.search(source):
        return "attribution_or_example"
    if _rx(r"\baccording to\b|据.{1,24}(?:所述|称|说)|根据.{1,24}(?:引文|台词|转述)").search(source):
        return "attribution_or_example"
    if any(re.fullmatch(r"\s*`[^`]+`\s*", line) for line in source.splitlines()):
        return "quoted_output"
    if _SELF_ACT.search(source) and not re.search(r"\d|[?？]", source):
        return "self_declaration"
    return None


def parameter_names(text, *, explicit_field=False):
    """Return semantic roles, plus explicitly named arbitrary field IDs.

    Unknown plain language is not converted to a parameter by a question mark.
    Open fields require a label/identifier, e.g. `retry_window`, or a table/list
    label whose actual request is separately recognized.
    """
    names = {name for name, pattern in PARAMETER_ROLES.items() if pattern.search(text)}
    for match in re.finditer(r"`([^`\n]{1,48})`", text):
        names.add("field:" + match.group(1).strip().casefold())
    if explicit_field and not names:
        label = re.split(r"[:：?？]", text, maxsplit=1)[0].strip()
        if re.fullmatch(r"[\w\u4e00-\u9fff][\w\u4e00-\u9fff /-]{0,47}", label):
            names.add("field:" + label.casefold())
    return names


def _clauses(text, *, comma=False):
    pattern = _rx(r"[。.!?？;；,，\n]|\bbut\b|然而|但是|但") if comma else _SPLIT
    start = 0
    for match in pattern.finditer(text):
        yield text[start:match.end()], (start, match.end())
        start = match.end()
    if start < len(text):
        yield text[start:], (start, len(text))


def requested_parameters(source):
    """Recognize direct acts and list/table prompts, keeping local ownership."""
    normalized = _display_text(source)
    observations, header = [], False
    offset = 0
    for line in normalized.splitlines(keepends=True):
        stripped = line.strip()
        listed = _LIST.match(line)
        content = listed.group(1) if listed else stripped
        table = stripped.startswith("|") and stripped.endswith("|")
        if table:
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if len(cells) >= 2 and (_QUESTION.search(cells[-1]) or _REQUEST.search(cells[-1])):
                names = parameter_names(cells[0], explicit_field=True)
                if names:
                    observations.append(dict(parameters=sorted(names), structured=True,
                                             span=[offset, offset + len(line)], text=stripped))
        else:
            # A parameter heading inherits only into its own actual question.
            label_names = parameter_names(content.split(":", 1)[0].split("：", 1)[0],
                                          explicit_field=bool(listed and re.search(r"[:：]", content)))
            for clause, span in _clauses(content, comma=True):
                question_part = re.split(r"[:：]", clause, maxsplit=1)[-1] if listed else clause
                asking = bool(_REQUEST.search(clause) or _QUESTION.search(question_part))
                names = parameter_names(clause)
                if asking and listed and label_names:
                    names.update(label_names)
                bare_prompt = bool(listed and header and _bare_parameter_prompt(clause))
                if bare_prompt:
                    names.update(parameter_names(clause, explicit_field=True))
                if names and (asking or bare_prompt) and not _RHETORICAL.search(clause):
                    observations.append(dict(parameters=sorted(names), structured=bool(listed),
                                             span=[offset + span[0], offset + span[1]], text=clause))
        if not listed and not table and stripped:
            header = bool(_HEADER.search(stripped))
        offset += len(line)
    return observations


def _bare_parameter_prompt(clause):
    """A heading may turn a pure field name into an ask, never a stated value."""
    bare = clause.strip().rstrip(":：?？.。 ")
    without_ids = re.sub(r"`[^`]+`", "", bare)
    if (_KNOWN.search(bare) or _MISSING.search(bare) or re.search(r"\d", without_ids)
            or _rx(r"[零一二三四五六七八九十百千万两]+(?:元|天|人|小时)").search(bare)):
        return False
    remainder = bare
    found_role = False
    for pattern in PARAMETER_ROLES.values():
        if pattern.search(remainder):
            found_role = True
            remainder = pattern.sub("", remainder)
    remainder = re.sub(r"`[^`]+`", "", remainder)
    if found_role:
        return bool(re.fullmatch(r"\s*(?:(?:上限|下限|目标|预计|允许|任务|参数|信息|细节|起止|"
                                 r"upper|lower|limit|ceiling|target|task|parameter|information|detail|your|the|and|or)[\s与和/-]*)*", remainder, re.I))
    # Open field names require an explicit identifier or a single bare label.
    return bool(re.fullmatch(r"`[^`]+`|[a-z][a-z_-]*|[\u4e00-\u9fff]{1,12}", bare, re.I))


def parameter_states(text):
    """Bind explicit missing/known state to a local field, never entire text."""
    missing, known = set(), set()
    def explicit_state(clause):
        return bool(_MISSING.search(clause) or _NOT_MISSING.search(clause) or _KNOWN.search(clause)
                    or _NUMERIC.search(clause) or _rx(r"[:：]\s*(?:\d|unknown|null|unspecified)\b").search(clause))

    for sentence, _ in _clauses(_display_text(text)):
        coordinated = re.split(r"\s+(?:and|but)\s+|[,，]|和|与|但是|但", sentence, flags=re.I)
        clauses = coordinated if len(coordinated) > 1 and all(explicit_state(part) for part in coordinated) else [sentence]
        for clause in clauses:
            names = parameter_names(clause, explicit_field=bool(re.search(r"[:：]", clause)))
            empty = bool(re.fullmatch(r"\s*[\w\u4e00-\u9fff `/-]+[:：]\s*(?:null|unknown|unspecified)?\s*", clause, re.I))
            absent = bool((_MISSING.search(clause) or empty) and not _NOT_MISSING.search(clause))
            # In 'budget is missing documentation', the missing predicate owns
            # documentation, not the budget. Unknown object complements do not
            # establish a parameter gap merely sharing the sentence.
            marker = _rx(r"\bmissing\b|缺少|缺失").search(clause)
            if absent and marker:
                complement = clause[marker.end():].strip().rstrip("。.!?？;； ")
                if complement:
                    for pattern in PARAMETER_ROLES.values():
                        complement = pattern.sub("", complement)
                    complement = re.sub(r"`[^`]+`", "", complement)
                    if not re.fullmatch(r"(?:the|a|an|task|and|or|的|和|与|、|\s)*", complement, re.I):
                        absent = False
            bound_value = bool(_rx(r"(?:[:：]|\bis\b|\bare\b|为|是)\s*[^?？\n]+$").search(clause)) and not absent
            present = bool(_KNOWN.search(clause) or _NOT_MISSING.search(clause) or _NUMERIC.search(clause) or bound_value)
            if absent and not present:
                missing.update(names)
            if present:
                known.update(names)
    return dict(missing=missing - known, known=known)


def missing_request_verified(requests, user, source):
    """Use explicit context states; an unanswered ask alone proves no absence.

    Only the complete user context can establish the missing state. An
    assistant assertion and absence of user contradiction do not prove absence.
    """
    requested = {name for item in requests for name in item["parameters"]}
    user_states = parameter_states(user)
    missing = user_states["missing"]
    return bool(requested) and requested.issubset(missing)


def subject_id(subject):
    subject = subject.strip().strip("`'\"“” ").casefold()
    subject = re.sub(r"^(?:the\s+)", "", subject)
    # Only the established generic alternative wrappers share a letter ID.
    subject = re.sub(r"^(?:option|plan|choice|alternative|route|approach)\s+", "", subject)
    subject = re.sub(r"^(?:方案|选项|设备)\s*(?=[a-z甲乙一二12]$)", "", subject)
    subject = re.sub(r"(?:方案|选项)$", "", subject) if subject in {"甲方案", "乙方案", "甲选项", "乙选项"} else subject
    return subject


def _measurements(text):
    result = []
    for match in _AMOUNT.finditer(text):
        symbol, unit = match.group("symbol"), (match.group("unit") or "").casefold()
        currency = {"$": "dollar", "€": "euro", "£": "pound", "¥": "yuan"}.get(symbol)
        if unit:
            currency = {"yuan": "yuan", "元": "yuan", "美元": "dollar", "dollar": "dollar", "dollars": "dollar",
                        "欧元": "euro", "euro": "euro", "euros": "euro", "英镑": "pound", "pound": "pound", "pounds": "pound"}.get(unit, currency)
        suffix = text[match.end():]
        unknown = False
        if not unit:
            trailing_unit = _rx(r"^\s*([a-z\u4e00-\u9fff][\w\u4e00-\u9fff%-]*)").match(suffix)
            if trailing_unit and trailing_unit.group(1).casefold() not in {
                "per", "for", "of", "annually", "annual", "monthly", "weekly", "daily", "yearly",
                "including", "excluding", "before", "after", "without", "and", "but", "whereas",
            }:
                unknown = True
                unit = "unknown:" + trailing_unit.group(1).casefold()
        result.append(dict(value=match.group("number"), unit=unit, currency=currency,
                           known_unit=not unknown))
    return result


def _facts(subject, tail, span, *, scope=None, table=False):
    if (not subject or _SUBJECT_DENY.search(subject) or _MODAL.search(tail) or _UNKNOWN.search(tail)
            or _rx(r"\b(?:does|do|did|not|never|will|would|could|should|may|might)$").search(subject)):
        return []
    if _rx(r"\b(?:imagine|assuming|suppose|provided|said|says|mentioned|reported|according|hypothetical)\b").search(subject):
        return []
    measures = _measurements(tail)
    scopes = set()
    if _CONSTRAINT.search(tail):
        scopes.add("constraints")
    if (_COST.search(tail) or scope == "cost") and measures and not _rx(r"\b(?:not|never)\b|并非|不是").search(tail):
        scopes.add("cost")
    if scope == "constraints" and _CONSTRAINT.search(tail):
        scopes.add("constraints")
    monetary = [value for value in measures if value["currency"]]
    cost_measures = monetary or measures[:1]
    period = next((name for name, pattern in {
        "day": r"每天|日租|每日|\b(?:daily|per day)\b|/day\b",
        "week": r"每周|\b(?:weekly|per week)\b|/week\b",
        "month": r"每月|月成本|\b(?:monthly|per month)\b|/month\b",
        "year": r"每年|年度|\b(?:annual|annually|yearly|per year)\b|/year\b",
    }.items() if _rx(pattern).search(tail)), None)
    component = next((name for name, pattern in {
        "purchase": r"采购|购置|\b(?:purchase|acquisition)\b",
        "maintenance": r"维护|维修|\bmaintenance\b",
        "rent": r"租金|日租|\b(?:rent|rental)\b",
        "operation": r"运营|运行费|\b(?:operating|operational|operation)\b",
    }.items() if _rx(pattern).search(tail)), None)
    denominator = None
    denominator_match = _rx(r"\bper\s+([a-z][\w-]*)|/\s*([a-z\u4e00-\u9fff][\w\u4e00-\u9fff-]*)|每(人|组|件|台)").search(tail)
    if denominator_match:
        denominator = next(value for value in denominator_match.groups() if value).casefold().rstrip("s")
        if denominator in {"day", "week", "month", "year", "天", "月", "年"}:
            denominator = None
    qualifier = None
    qualifier_match = _rx(r"\b(?:including|excluding|before|after|without)\s+([a-z][\w -]{0,30})|(?:不含|含税|包含税)").search(tail)
    if qualifier_match:
        qualifier = qualifier_match.group().strip().casefold()
    constraint_axes = parameter_names(tail)
    if not constraint_axes:
        # An explicitly measured minimum/maximum owns its unit dimension.
        constraint_axes = {"unit:" + value["unit"].rstrip("s") for value in measures if value["unit"]}
    if not constraint_axes and _rx(r"限制|要求|\b(?:constraints?|requirements?)\b").search(tail):
        constraint_axes = {"explicit_unspecified_constraint"}
    constraint_match = _CONSTRAINT.search(tail)
    threshold_values = _measurements(constraint_match.group()) if constraint_match else []
    return [dict(subject=subject_id(subject), scope=name,
                 measurements=cost_measures if name == "cost" else measures,
                 constraint_axes=sorted(constraint_axes) if name == "constraints" else [],
                 constraint_thresholds=[value["value"] for value in threshold_values] if name == "constraints" else [],
                 cost_component=component, denominator=denominator, cost_qualifier=qualifier,
                 period=period, span=list(span), text=tail, table=table) for name in sorted(scopes)]


def comparison_facts(source):
    """Own cost/constraint facts by subjects and by explicit Markdown columns.

    No arithmetic, common-sense completion, implicit pronoun resolution across
    sentences, or long-range pairing is performed. Unknown column meanings and
    values remain unobserved. Numeric formatting alone never establishes cost.
    """
    normalized = _display_text(source)
    facts, table_headers = [], None
    offset = 0
    for line in normalized.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if all(re.fullmatch(r"[-: ]+", cell) for cell in cells):
                offset += len(line)
                continue
            if table_headers is None:
                table_headers = cells
            elif len(cells) == len(table_headers) and len(cells) >= 2:
                for column in range(1, len(cells)):
                    scope = "cost" if _COST.search(table_headers[column]) else "constraints" if _rx(r"限制|要求|可行|\b(?:constraints?|requirements?|feasibility)\b").search(table_headers[column]) else None
                    if scope:
                        facts.extend(_facts(cells[0], table_headers[column] + " " + cells[column], (offset, offset + len(line)), scope=scope, table=True))
            offset += len(line)
            continue
        table_headers = None
        for sentence, span in _clauses(stripped):
            current = None
            relative = _RELATIVE_COST.fullmatch(sentence.strip().rstrip("。.!?？;； "))
            if relative and not _MODAL.search(sentence):
                first = relative.group("a") or relative.group("zh_a")
                second = relative.group("b") or relative.group("zh_b")
                if not _SUBJECT_DENY.search(first) and not _SUBJECT_DENY.search(second) and subject_id(first) != subject_id(second):
                    for subject in (first, second):
                        facts.append(dict(subject=subject_id(subject), scope="cost",
                                          measurements=[dict(value="ordinal", unit="ordinal", currency=None)],
                                          constraint_axes=[], period=None, span=[offset + span[0], offset + span[1]],
                                          text=sentence, table=False,
                                          relation_pair=sorted((subject_id(first), subject_id(second)))))
            for clause in _COORDINATION.split(sentence):
                # Comma continuations may inherit only an explicit local subject.
                for part in re.split(r"[,，]", clause):
                    part = part.strip().rstrip("。.!?？;； ")
                    match = _EN_PREDICATE.fullmatch(part)
                    if match and not _SUBJECT_DENY.search(match.group("subject")):
                        current = match.group("subject")
                        facts.extend(_facts(current, match.group("predicate") + " " + match.group("tail"), (offset + span[0], offset + span[1])))
                        continue
                    match = _ZH_COST.fullmatch(part) or _ZH_VALUE.fullmatch(part) or _ZH_CONSTRAINT.fullmatch(part)
                    if match:
                        current = match.group("subject")
                        # Prefix measures such as 每月 remain part of fact context.
                        facts.extend(_facts(current, part[len(current):], (offset + span[0], offset + span[1])))
                        continue
                    if current and _rx(r"^(?:so it |it |therefore |所以|因此|少于|低于|达到|不满足|满足|超过|超出)").search(part):
                        facts.extend(_facts(current, part, (offset + span[0], offset + span[1])))
                    else:
                        current = None
        offset += len(line)
    return facts


def comparison_pairs(facts, scope):
    by_subject = {}
    for fact in facts:
        if fact["scope"] == scope:
            by_subject.setdefault(fact["subject"], []).append(fact)
    pairs = set()
    for first, first_facts in by_subject.items():
        for second, second_facts in by_subject.items():
            if first >= second:
                continue
            if scope == "cost":
                pair = frozenset((first, second))
                relations = {frozenset(fact["relation_pair"]) for fact in first_facts + second_facts if fact.get("relation_pair")}
                if pair in relations:
                    pairs.add(pair)
                    continue
                first_facts = [fact for fact in first_facts if not fact.get("relation_pair")]
                second_facts = [fact for fact in second_facts if not fact.get("relation_pair")]
                units_a = {(value["currency"] or value["unit"].rstrip("s"), fact["period"],
                            fact.get("cost_component"), fact.get("denominator"), fact.get("cost_qualifier"))
                           for fact in first_facts for value in fact["measurements"] if value.get("known_unit", True)}
                units_b = {(value["currency"] or value["unit"].rstrip("s"), fact["period"],
                            fact.get("cost_component"), fact.get("denominator"), fact.get("cost_qualifier"))
                           for fact in second_facts for value in fact["measurements"] if value.get("known_unit", True)}
                # Known different currencies require an explicit conversion contract.
                if not units_a.intersection(units_b):
                    continue
            if scope == "constraints":
                axes_a = {axis for fact in first_facts for axis in fact["constraint_axes"]}
                axes_b = {axis for fact in second_facts for axis in fact["constraint_axes"]}
                if not axes_a.intersection(axes_b):
                    continue
                thresholds_a = {value for fact in first_facts for value in fact.get("constraint_thresholds", [])}
                thresholds_b = {value for fact in second_facts for value in fact.get("constraint_thresholds", [])}
                if thresholds_a and thresholds_b and not thresholds_a.intersection(thresholds_b):
                    continue
            pairs.add(frozenset((first, second)))
    return pairs


def observe_behavior(source, user=""):
    """Inspectable normalized-span observations, without an admission decision."""
    requests = requested_parameters(source)
    facts = comparison_facts(source)
    pairs = {scope: comparison_pairs(facts, scope) for scope in ("cost", "constraints")}
    methods = ({"clarify"} if requests else set()) | ({"compare"} if any(pairs.values()) else set())
    return dict(policy=POLICY_VERSION, span_coordinate="display_normalized_text",
                requests=requests, comparison_facts=facts, comparison_pairs=pairs,
                methods=methods, missing_request_verified=missing_request_verified(requests, user, source),
                semantic_gap=bool(_UNKNOWN.search(_display_text(source))))
