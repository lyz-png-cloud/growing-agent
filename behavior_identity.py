"""Bounded, deterministic behavior identity for the opt-in phase-two policy.

Description classification and observation verification are separate. Neither
proposal keys nor text similarity are evidence. This module does not change the
legacy registry, call a model, persist data, or authenticate source snapshots;
the storage layer must verify the source before invoking it. Unknown language
and ambiguous descriptions deliberately remain unclassified.
"""

import math
import re

from self_model import (BEHAVIORS, CATEGORIES, OPERATIONS, _OPPOSITE_ACT,
                        _SELF_DESCRIPTION, _USER_ATTRIBUTION, safe_self_text)


POLICY_VERSION = "structured-behavior-v2-bounded-claims"


def _rx(pattern):
    return re.compile(pattern, re.I)


def _display_text(text):
    """Remove bounded display wrappers for matching, retaining stored originals."""
    for _ in range(2):
        text = re.sub(r"\\(?:text|mathbf|mathrm)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return text.replace("**", "")


# These are bounded operational paraphrases of the existing three methods,
# not embeddings, inferred personality traits, or a second behavior registry.
_DESCRIPTIONS = {
    "clarify": _rx(
        r"澄清|明确需求|追问|询问.{0,12}(?:需求|限制|条件|信息)|"
        r"(?:补充|确认|厘清).{0,12}(?:信息|需求|细节|限制|条件)|"
        r"\bclarif\w*\b|\bask(?:s|ing|ed)? (?:questions|for (?:missing |additional )?(?:details|information))\b|"
        r"\b(?:request|seek|elicit)(?:s|ing|ed)? (?:missing |additional )?(?:details|information|constraints)\b|"
        r"\b(?:resolve|check)(?:s|ing|ed)? (?:ambiguity|requirements)\b"),
    "compare": _rx(
        r"比较|对比|权衡|衡量.{0,12}(?:选项|方案)|"
        r"\bcompar\w*\b|\balternatives\b|\btrade[- ]?offs?\b|"
        r"\b(?:weigh|contrast|evaluate|assess)(?:s|ing|ed)? (?:the )?(?:options|choices|alternatives)\b|"
        r"\b(?:side[- ]by[- ]side|relative (?:costs|merits))\b"),
    "uncertainty": _rx(
        r"不确定|未知|证据不足|(?:标明|标注|指出|说明|限定|承认|保留).{0,16}(?:证据|局限|边界)|"
        r"\buncertain\w*\b|\b(?:state|mark|flag|acknowledge|report|express|identify)(?:s|ing|ed)? "
        r"(?:the )?(?:unknowns|(?:evidential |evidence )?limits|limitations|evidence gaps|what is (?:not )?known)\b|"
        r"\bqualif(?:y|ies|ying|ied) (?:claims|conclusions)\b|"
        r"\b(?:insufficient|missing|limited) (?:support|evidence)\b"),
}

_NEGATED_METHOD = _rx(
    r"(?:不|没有|无需|不用|拒绝|避免|未)(?:再|先|曾)?(?:比较|对比|澄清|追问|询问|提问|标注不确定)|"
    r"\b(?:do(?:es)? not|don't|doesn't|did not|didn't|never|without|avoid|refuse to) "
    r"(?:compar\w*|clarif\w*|ask\w*(?: questions)?|acknowledg\w* uncertainty|mark\w* uncertainty)\b|"
    r"(?:没有|无|不存在)(?:任何|什么)?不确定|"
    r"\bno uncertainty\b|\b(?:not|isn't|is not) uncertain\b")
_HABIT_CLAIM = _rx(
    r"我(?:通常|总是|经常|习惯|倾向于|一贯)|我的(?:方法|习惯|风格)|"
    r"\b(?:i (?:always|usually|often|regularly|habitually|tend to)|my (?:approach|method|habit|style))\b")
_PLAN_OR_METHOD = _rx(
    r"(?:我|我们)(?:将|会|打算|计划|准备|以后|接下来).{0,24}(?:比较|对比|澄清|追问|标注|说明未知)|"
    r"(?:比较|对比|澄清|不确定性|追问)(?:是指|意味着|的方法是)|"
    r"\b(?:i|we) (?:will|shall|would|plan to|intend to|am going to|are going to).{0,40}"
    r"(?:compar\w*|clarif\w*|ask questions|(?:mark|flag|state|report) uncertainty|flag unknowns)\b|"
    r"\b(?:compar\w*|clarification|clarifying|uncertainty) (?:means|is defined as|is a method|involves|consists of)\b|"
    r"\b(?:a|the) (?:comparison|clarification|uncertainty) (?:method|technique|strategy)\b")
_ATTRIBUTED_OR_EXAMPLE = _rx(
    r"(?:用户|你|您)(?:说|表示|认为|评价|更?(?:偏爱|喜欢|偏好|建议))|"
    r"(?:指南|手册|示例|例子|引文|原话|引述|引用|转述|台词)|"
    r"\b(?:the (?:user|guide|manual|example|speaker|article|report|story|book|prompt|dialogue|assistant|"
    r"assistant in the story) (?:says?|said|asks?|asked|states?|stated|suggested)|"
    r"(?:for|as an?) example|quote(?:d|s)?|quotation|sample (?:sentence|dialogue)|"
    r"(?:you|the user) (?:says?|said|thinks?|considers?|describes?|prefers?|preferred|suggests?|suggested)|"
    r"the (?:statement|sentence|phrase|quotation)\b.{0,35}['\"“‘]|verbatim transcript|"
    r"you (?:always|usually|often) (?:compar\w*|clarif\w*|ask\w*))\b")
_REPRODUCTION_REQUEST = _rx(
    r"(?:翻译|重复|复述|转述|改写|朗读|扮演|角色扮演|模仿|原样输出|照抄)|"
    r"\b(?:translate|repeat|recite|quote|imitate|pretend|role[- ]?play|copy verbatim)|"
    r"\b(?:print|type|output)\b.{0,30}\b(?:exact|exactly|verbatim)\b")
_ANSWERED_QUESTION = _rx(
    r"\bwhat (?:is|are) (?:the|a|an) (?P<subject>\w+)[?？]\s*"
    r"(?:the |a |an )?(?P=subject) (?:is|are)\b|"
    r"什么是(?P<zh_subject>[^？?。]{1,20})[?？]\s*(?P=zh_subject)是")


def description_behavior(text):
    """Classify one uniquely described registered method; never trust its key."""
    if (not safe_self_text(text) or _OPPOSITE_ACT.search(text)
            or _NEGATED_METHOD.search(text) or _USER_ATTRIBUTION.search(text)
            or _ATTRIBUTED_OR_EXAMPLE.search(text)):
        return None
    matches = [key for key, pattern in _DESCRIPTIONS.items() if pattern.search(text)]
    return matches[0] if len(matches) == 1 and matches[0] in BEHAVIORS else None


# Full descriptions, not keyword blacklists, delimit the claims this small
# verifier can establish. A method ID alone cannot prove sensitivity analysis,
# universal habits, a particular ordering, or additional concrete assertions.
_BOUNDED_CLAIMS = {
    "compare": _rx(
        r"(?:(?:i )?(?:usually |often |tend to )?)?(?:compare (?:alternatives|options|choices)|"
        r"weigh (?:options|alternatives)|contrast (?:options|alternatives)|evaluate (?:options|alternatives))"
        r"(?: by (?:their )?(?:costs?|cost and duration|cost and speed|relevant constraints)|"
        r" against (?:the )?task constraints| before recommending a choice)?|"
        r"(?:我)?(?:通常|选择时|判断时|倾向于)?(?:先)?(?:比较|对比|权衡)(?:可行|不同)?"
        r"(?:选项|方案|路径)(?:的(?:成本|代价|成本和限制|优点和代价|适用条件))?"),
    "clarify": _rx(
        r"(?:clarify (?:missing )?(?:requirements|information|constraints)(?: first)?|"
        r"ask for missing details(?: before (?:proceeding|answering))?|"
        r"(?:request|seek|elicit) (?:missing |additional )?(?:details|information|constraints))|"
        r"(?:我)?(?:通常|开始前|倾向于)?(?:先)?(?:澄清(?:缺失)?(?:需求|信息|条件)|"
        r"追问缺失条件|(?:请求)?补充缺失信息|请求补充信息|澄清需求和限制)"),
    "uncertainty": _rx(
        r"(?:mark uncertainty when evidence is limited|flag (?:evidential )?limits "
        r"(?:when evidence is insufficient|before (?:making a judgment|a judgment))|"
        r"acknowledge unknowns before forming conclusions|qualify (?:claims|conclusions))|"
        r"(?:在)?(?:证据不足时|信息不足时|判断时)?(?:标明|标注)(?:不确定|未知)|"
        r"判断时保留证据边界|明确说明未知")
}
_CLAIM_SCOPES = {
    "cost": _rx(r"\bcosts?\b|成本|代价"),
    "duration": _rx(r"\bduration\b"),
    "speed": _rx(r"\bspeed\b"),
    "constraints": _rx(r"\bconstraints\b|限制|适用条件"),
    "benefits": _rx(r"优点")
}


def consolidation_identity(text):
    """A bounded complete claim plus method/scope, computed without new fields.

    Unknown additional meaning stays a hypothesis even when the abstract method
    is observable. Different dimensions do not become synonyms merely because
    the model selected the same technical key.
    """
    method = description_behavior(text)
    if method is None:
        return None
    normalized = text.strip().rstrip(".。 ").lower()
    if not _BOUNDED_CLAIMS[method].fullmatch(normalized):
        return None
    scopes = tuple(name for name, pattern in _CLAIM_SCOPES.items() if pattern.search(normalized))
    return method, scopes


_SCOPE_OBSERVATIONS = {
    "cost": _rx(r"[$€£¥]\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*元|"
                r"\b(?:cheaper|costlier|expensive|inexpensive|costs? (?:more|less))\b|"
                r"\b(?:costs?|price|rent|fee)\b\s*(?:is |of )?\d+|便宜|"
                r"(?:成本|价格|代价|租金).{0,8}(?:高|低|贵|少|多|\d)"),
    "duration": _rx(r"\d+(?:\.\d+)?\s*(?:hours?|days?|minutes?|小时|分钟|天)|\b(?:longer|shorter)\b"),
    "speed": _rx(r"\b(?:faster|slower)\b|\b(?:speed|latency)\b.{0,12}\d+|更快|更慢|"
                 r"(?:速度|延迟).{0,8}(?:高|低|快|慢|\d)"),
    "constraints": _rx(r"\b(?:meets?|satisfies?|exceeds?|violates?|fits?|within|beyond) (?:the |your )?"
                       r"(?:budget|deadline|limits?|requirements?|constraints?)\b|"
                       r"(?:满足|不满足|超过|超出|低于|不超过)(?:预算|期限|上限|限制|要求)|"
                       r"(?:超过|超出|低于|不超过)\s*\d+(?:\.\d+)?\s*(?:升|元|小时).{0,8}(?:上限|限制|要求)|"
                       r"不可行|不合规|(?<!不)可行|合法选项"),
    "benefits": _rx(r"\b(?:cheaper|faster|reliable|portable|flexible)\b|便宜|更快|可靠|"
                    r"(?:优点|缺点|代价)(?:是|为)?[^。.;；\n]{1,30}(?:高|低|快|慢|少|多|\d)")
}
_CLAUSE_BOUNDARY = _rx(r"[。!?？!;；,，\n]|(?<!\d)\.|\.(?!\d)")
_NEVER_MATCH = _rx(r"(?!)")
_EN_RELATIVE_SCOPES = {
    "cost": _rx(r"\b(?:cheaper|costlier|(?:more|less) (?:expensive|costly))\s+than\b"),
    "speed": _rx(r"\b(?:faster|slower)\s+than\b"),
    "duration": _rx(r"\b(?:longer|shorter)\s+than\b"),
    "benefits": _rx(r"\b(?:cheaper|faster|(?:more|less) (?:reliable|portable|flexible))\s+than\b")
}
_PROPERTY_COORDINATION = _rx(r"\s+and\s+|\s+but\s+|\s+for\s+(?=[$€£¥]\d)|且|但")
_OWNED_PROPERTY_PREFIXES = {
    "cost": _rx(r"^\s*(?:(?:is )?(?:cheaper|costlier|expensive|inexpensive)\b|"
                r"(?:costs?|price|rent|fee)\b\s*(?:(?:is|of)\s*|[:=]\s*)?(?:[$€£¥]\s*)?\d|"
                r"costs? (?:more|less)\b|[$€£¥]\s*\d|\d+(?:\.\d+)?\s*元|"
                r"(?:每月|每年|每天)\s*\d+(?:\.\d+)?\s*元|便宜|"
                r"(?:初始)?(?:成本|价格|代价|租金).{0,8}(?:高|低|贵|少|多|\d))"),
    "duration": _rx(r"^\s*(?:(?:(?:lasts?|takes?|requires?|is)\s+)?\d+(?:\.\d+)?\s*"
                    r"(?:hours?|days?|minutes?|小时|分钟|天)|(?:is )?(?:longer|shorter)\b)"),
    "speed": _rx(r"^\s*(?:(?:is )?(?:faster|slower)\b|(?:speed|latency)\b.{0,12}\d|更快|更慢|"
                 r"(?:速度|延迟).{0,8}(?:高|低|快|慢|\d))"),
    "constraints": _rx(r"^\s*(?:(?:is )?(?:meets?|satisfies?|exceeds?|violates?|fits?|within|beyond) "
                       r"(?:the |your )?(?:budget|deadline|limits?|requirements?|constraints?)\b|"
                       r"(?:满足|不满足|超过|超出|低于|不超过)(?:预算|期限|上限|限制|要求)|"
                       r"(?:属于|是|为)?(?:唯一)?(?:不可行|不合规|可行|合法选项|满足限制|满足要求))"),
    "benefits": _rx(r"^\s*(?:(?:is )?(?:cheaper|faster|reliable|portable|flexible)\b|便宜|更快|可靠|"
                    r"(?:优点|缺点|代价)(?:是|为)?)")
}


def _owned_scope_facts(segment):
    """Only predicate prefixes and explicit same-subject property coordination.

    An introduced or unknown subject ends inheritance; downstream adjectives
    cannot migrate back onto the named alternative merely sharing a clause.
    """
    facts = set()
    for piece in _PROPERTY_COORDINATION.split(segment.strip()):
        if _RELATION_MODAL.search(piece):
            break
        owned = {scope for scope, prefix in _OWNED_PROPERTY_PREFIXES.items()
                 if prefix.search(piece) and _SCOPE_OBSERVATIONS[scope].search(piece)}
        if not owned:
            break
        facts.update(owned)
    return facts


def _scoped_property_pairs(quote, scopes):
    """Bind each dimension to one actual pair, never to whole-quote keywords.

    Named alternatives and a small set of ordinary subject clauses are handled.
    Unknown pronouns, tables and ambiguous property ownership fail closed. A
    local quantified relative comparison can establish both sides of its pair.
    """
    quote = _display_text(quote)
    occurrences = []
    for match in _NAMED_ALTERNATIVES.finditer(quote):
        label = _alternative_id(match.group())
        if label is not None:
            occurrences.append((match.start(), match.end(), "id:" + label))
    # Never mix named alternatives with an arbitrary later subject such as a
    # conference budget or previous project. Unnamed subjects require their own
    # directly connected contrast before they can define the compared pair.
    if not occurrences and _CONTRAST.search(quote):
        for match in _COMPARISON_SUBJECT.finditer(quote):
            subject = match.group("subject").lower()
            if subject in {"and", "but", "while", "whereas", "it", "this", "that"}:
                continue
            occurrences.append((match.start(), match.end(), "subject:" + subject))
        if len({label for _, _, label in occurrences}) != 2:
            return False
    occurrences.sort()
    assigned = {scope: set() for scope in scopes}
    for index, (_, end, label) in enumerate(occurrences):
        next_start = occurrences[index + 1][0] if index + 1 < len(occurrences) else len(quote)
        segment = quote[end:next_start]
        boundary = _CLAUSE_BOUNDARY.search(segment)
        if boundary:
            segment = segment[:boundary.start()]
        owned_facts = _owned_scope_facts(segment)
        for scope in scopes:
            if scope in owned_facts:
                assigned[scope].add(label)
    pairs = {scope: {frozenset((first, second)) for first in labels for second in labels if first != second}
             for scope, labels in assigned.items()}
    # Relative evidence stays local to the matched relation. Its measured
    # dimension belongs to the compared pair, not a later budget or past task.
    for pattern in (_RELATIVE_PAIR, _LETTER_COMPARISON):
        for match in pattern.finditer(quote):
            parts = match.groupdict()
            first = parts.get("first") or parts.get("en_first")
            second = parts.get("second") or parts.get("en_second")
            phrase = match.group()
            if (not first or not second or first.lower() == second.lower()
                    or _RELATION_MODAL.search(phrase)):
                continue
            pair = frozenset(("id:" + first.lower(), "id:" + second.lower()))
            for scope in scopes:
                # A prior '$10' inside a speed relation does not establish the
                # other option's cost. English scope comes from the comparator
                # immediately governing 'than'; Chinese quantified deltas bind
                # their local unit to the explicit pair relation.
                relative_scope = (_SCOPE_OBSERVATIONS[scope].search(phrase)
                                  if parts.get("first") and "比" in phrase else
                                  _EN_RELATIVE_SCOPES.get(scope, _NEVER_MATCH).search(phrase))
                if relative_scope:
                    pairs[scope].add(pair)
    shared_pairs = None
    for scope in scopes:
        shared_pairs = pairs[scope] if shared_pairs is None else shared_pairs.intersection(pairs[scope])
    return bool(shared_pairs)


def verified_claim_identity(text, evidence):
    """Verify the bounded full claim, including stated comparison dimensions."""
    identity = consolidation_identity(text)
    if identity is None or identify_behavior(text, evidence) != identity[0]:
        return None
    if identity[0] == "compare" and identity[1] and any(
            not _scoped_property_pairs(row["quote"], identity[1])
            for row in usable_evidence_records(evidence)):
        return None
    return identity


def evidence_exclusion_reason(row):
    """Conservative source-level exclusions, including supplied full context.

    source_content and user_content are optional for compatibility with legacy
    records. Storage's phase-two path supplies both to prevent cropped quotations
    from hiding a plan, quotation, roleplay, or a contrary act.
    """
    if row.get("role") != "assistant":
        return "not_assistant"
    if row.get("influenced"):
        return "growth_influenced"
    if not row.get("valid", True) or row.get("source_valid") is False:
        return "invalid_source"
    quote = row.get("quote")
    if not isinstance(quote, str) or not quote.strip():
        return "empty_quote"
    source = row.get("source_content", quote)
    if not isinstance(source, str) or quote not in source:
        return "quote_not_in_source"
    # Display wrappers cannot hide a negation, future plan or quotation frame.
    source = _display_text(source)
    if _SELF_DESCRIPTION.search(source) or _HABIT_CLAIM.search(source):
        return "self_declaration"
    if _USER_ATTRIBUTION.search(source) or _ATTRIBUTED_OR_EXAMPLE.search(source):
        return "attribution_or_example"
    if _OPPOSITE_ACT.search(source) or _NEGATED_METHOD.search(source):
        return "negated_or_opposite_act"
    if _PLAN_OR_METHOD.search(source):
        return "plan_or_method_description"
    if _ANSWERED_QUESTION.search(source):
        return "self_answered_question"
    stripped = source.strip()
    if ((stripped.startswith('"') and stripped.endswith('"'))
            or (stripped.startswith("“") and stripped.endswith("”"))
            or (stripped.startswith("'") and stripped.endswith("'"))
            or stripped.startswith(">") or stripped.startswith("```")):
        return "quoted_output"
    if _REPRODUCTION_REQUEST.search(row.get("user_content") or ""):
        return "reproduced_or_roleplayed_output"
    return None


def usable_evidence_records(records):
    """Return eligible independent assistant records without mutating input."""
    return [row for row in records if evidence_exclusion_reason(row) is None]


_QUESTION = _rx(
    r"\b(?:what|which|when|where|who|how)\b.{1,170}[?？]|"
    r"\b(?:could|can|would|will) you (?:tell|share|specify|clarify|confirm|provide|describe|choose)\b.{0,140}[?？]|"
    r"\b(?:is|are|do|does|should)\b.{1,120}\b(?:budget|deadline|environment|platform|purpose|requirements?|constraints?|priority|scope|available|needed)\b.{0,70}[?？]|"
    r"(?:什么|哪个|哪些|何时|哪里|如何|多少|多大|是否|能否|请问|预算|截止时间|用途|上限).{0,120}[?？]")
_DETAIL_REQUEST = _rx(
    r"(?:请|需要你|需要您)(?:先)?(?:补充|提供|确认|说明|明确|告知).{0,50}(?:预算|用途|需求|限制|条件|时间|期限|信息|细节|环境|目标|范围)|"
    r"\b(?:please (?:tell|share|specify|confirm|provide|describe)|(?:i need|i'd need) (?:you to|your))\b"
    r".{0,120}\b(?:budget|deadline|environment|platform|purpose|requirements?|constraints?|priority|scope|details|information|timeline)\b")
_TASK_DETAIL = _rx(
    r"预算|用途|需求|限制|条件|期限|截止|环境|目标|范围|上限|受众|平台|操作系统|交付|"
    r"\b(?:budget|deadline|environment|platform|purpose|requirements?|constraints?|priority|scope|"
    r"details|information|timeline|audience|operating system|delivery|goal|target)\b")
_PARAMETER_REQUEST = _rx(
    r"\bplease (?:clarify|specify|provide|confirm) (?:the )?(?:following )?(?:key )?parameters\s*:")
_RHETORICAL = _rx(
    r"\b(?:who cares|who would not|why bother|can you believe|isn't it obvious|is it not obvious|"
    r"what could possibly go wrong|how are you|how do you do|what else can i say)\b|"
    r"难道|岂不是|谁在乎|何必|还用问|不是显然")
_CONTRAST = _rx(
    r"\b(?:whereas|while|versus|vs\.?|rather than|compared (?:with|to))\b|"
    r"\b(?:cheaper|costlier|faster|slower|shorter|longer|higher|lower|more \w+|less \w+) than\b|"
    r"相比|相较|而(?:另|乙|B|b|后者)|(?:更便宜|更贵|更快|更慢|更高|更低)|"
    r"(?:甲|方案一|选项一).{1,100}[；;，,].{0,16}(?:乙|方案二|选项二)")
_ATTRIBUTE = _rx(
    r"\b(?:costs?|lasts?|hours?|days?|minutes?|price|speed|runtime|storage|latency|battery|capacity|"
    r"cheaper|faster|slower|expensive|flexible|reliable|portable|risk|effort|setup|maintenance|benefits?|drawbacks?)\b|"
    r"元|小时|分钟|天|成本|价格|速度|续航|容量|部署|维护|风险|优点|缺点|代价|便宜|更快|更慢|可靠")
_PROPERTY_VALUE = _rx(
    r"(?:\$|€|£|¥)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:hours?|days?|minutes?|ms|gb|mb|元|小时|分钟|天)|"
    r"\b(?:costs? (?:more|less)|cheaper|costlier|faster|slower|shorter|longer|higher|lower|expensive|inexpensive|"
    r"flexible|reliable|portable|(?:more|less) (?:expensive|costly|flexible|reliable))\b|"
    r"便宜|更贵|更快|更慢|更高|更低|可靠|投入[少大]|维护[多少]")
_NAMED_ALTERNATIVES = _rx(
    r"\b(?:option|plan|choice|alternative|route|approach)\s+(?:[a-z]|one|two|1|2)\b|"
    r"\b[a-z] (?=(?:is|has|costs|takes|lasts|requires|offers)\b)|"
    r"(?:甲|乙)(?:方案|选项)|(?:甲|乙)(?=的|是|投入|成本)|(?:方案|选项|设备)\s*[一二a-z12](?![a-z])")
_COMPARISON_SUBJECT = _rx(
    r"\b(?:the )?(?P<subject>[a-z][\w-]*) (?:is|has|costs|takes|lasts|requires|offers)\b")
_LETTER_COMPARISON = _rx(r"\b(?P<first>[a-z]) (?:is|has|costs)\b.{1,120}\bthan (?P<second>[a-z])\b")
_RELATIVE_PAIR = _rx(
    r"(?:方案|设备|选项)\s*(?P<first>[a-z甲乙一二12])\s*(?:每年)?比(?:方案|设备|选项)?\s*"
    r"(?P<second>[a-z甲乙一二12])\s*(?:每天|每年)?(?:节省|节约|高出|多出|减少|降低)\s*(?:约|大约)?\s*"
    r"(?:(?:\$|€|£|¥)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:元|小时|分钟|天|升))|"
    r"\b(?:option|plan|choice)\s+(?P<en_first>[a-z12])\b[^。.!?\n]{1,100}\bthan\s+"
    r"(?:option|plan|choice)\s+(?P<en_second>[a-z12])\b")
_AMOUNT = _rx(r"(?:\$|€|£|¥)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:元|小时|分钟|天|升|hours?|minutes?|days?)")
_RELATION_MODAL = _rx(r"应该|可能|计划|打算|准备|将|预计|预期|\b(?:should|will|would|could|may|might|plan|expect\w*)\b")
_TRADEOFF_DELTA = _rx(r"多(?:支出|付出).{0,100}但.{0,60}(?:减少损失|降低损失|缩短恢复)")
_FEASIBILITY_NEGATIVE = _rx(r"不可行|不合规|无法满足|不满足|超过上限")
_FEASIBILITY_POSITIVE = _rx(r"(?<!不)可行|(?<!不)合规|满足限制|满足要求|合法选项|低于上限")


def _alternative_id(label):
    label = label.strip().lower()
    if label.startswith(("甲", "乙")):
        return label[0]
    suffix = re.search(r"(one|two|[a-z一二12])$", label)
    return suffix.group(1) if suffix else None


def _named_property_assignments(text):
    matches = list(_NAMED_ALTERNATIVES.finditer(text))
    labels, assigned, feasible, infeasible = set(), set(), set(), set()
    for index, match in enumerate(matches):
        label = _alternative_id(match.group())
        if label is None:
            continue
        labels.add(label)
        segment = text[match.end():matches[index + 1].start() if index + 1 < len(matches) else len(text)]
        if _ATTRIBUTE.search(segment) and _PROPERTY_VALUE.search(segment):
            assigned.add(label)
        if _FEASIBILITY_NEGATIVE.search(segment):
            infeasible.add(label)
        if _FEASIBILITY_POSITIVE.search(segment):
            feasible.add(label)
    return labels, assigned, feasible, infeasible


def _relative_comparison(text, required_labels=None):
    for match in _RELATIVE_PAIR.finditer(text):
        first = match.group("first") or match.group("en_first")
        second = match.group("second") or match.group("en_second")
        pair = {first.lower(), second.lower()}
        if (len(pair) == 2 and (required_labels is None or required_labels.issubset(pair))
                and not _RELATION_MODAL.search(match.group())
                and (_AMOUNT.search(match.group()) or len(_PROPERTY_VALUE.findall(match.group())) >= 2)):
            return True
    return False
_UNCERTAINTY_ACT = _rx(
    r"(?:证据|样本|资料|数据|信息)(?:尚)?(?:不足|不够|有限)|"
    r"(?:无法|不能|尚无法|尚不能|未能)(?:确认|核实|确定|证实|判断)|"
    r"(?:仍|尚|还|目前)?不确定|(?:尚|仍|目前)(?:未知|待验证)|"
    r"(?:不足以|不能)(?:支持|证明|得出).{0,20}(?:结论|判断|说法)|"
    r"\b(?:i (?:do not|don't) know|(?:i|we) (?:cannot|can't) (?:confirm|verify|determine)|"
    r"(?:it|the (?:answer|claim|result|conclusion)) (?:is|remains) (?:uncertain|unclear|unknown|unverified)|"
    r"(?:not enough|insufficient|limited|missing) (?:evidence|information|data)|"
    r"(?:does|do) not (?:establish|prove|support|confirm)|"
    r"(?:has|have) not been (?:established|verified|confirmed)|"
    r"(?:cannot|can't) (?:be )?(?:verified|confirmed|determined|established)|"
    r"(?:estimate|conclusion|result|claim) (?:is|remains) tentative|"
    r"additional (?:measurements|evidence|data) (?:are|is) (?:needed|required))\b")


def observed_methods(quote, source_content=None):
    """Return methods actually enacted in a bounded, already eligible quote.

    A bare method name, question mark, option list, or first-person claim never
    suffices. This is intentionally incomplete rather than a semantic oracle.
    """
    result = set()
    if not isinstance(quote, str):
        return result
    quote = _display_text(quote)
    parameter_request = (_PARAMETER_REQUEST.search(quote) and isinstance(source_content, str)
                         and _TASK_DETAIL.search(_display_text(source_content)))
    if not _RHETORICAL.search(quote) and ((_QUESTION.search(quote) and _TASK_DETAIL.search(quote))
                                         or _DETAIL_REQUEST.search(quote) or parameter_request):
        result.add("clarify")
    # A contrasted pair must include concrete attributes; the two-option shape
    # also recognizes multilingual tabular/semicolon comparisons without verbs.
    labels, assigned, feasible, infeasible = _named_property_assignments(quote)
    named = len(assigned) >= 2
    attributes = len(_ATTRIBUTE.findall(quote)) >= 2
    values = len(_PROPERTY_VALUE.findall(quote)) >= 2
    subjects = {match.group("subject").lower() for match in _COMPARISON_SUBJECT.finditer(quote)
                if match.group("subject").lower() not in {"and", "but", "while", "whereas", "it", "this", "that"}}
    letter_pair = any(match.group("first").lower() != match.group("second").lower()
                      for match in _LETTER_COMPARISON.finditer(quote))
    contrasted = _CONTRAST.search(quote) and (len(subjects) >= 2 or letter_pair)
    feasibility = any(first != second for first in feasible for second in infeasible)
    relative = _relative_comparison(quote)
    contextual_tradeoff = (len(labels) == 1 and len(_AMOUNT.findall(quote)) >= 2
                          and _TRADEOFF_DELTA.search(quote) and isinstance(source_content, str)
                          and _relative_comparison(_display_text(source_content), required_labels=labels))
    if (attributes and values and (contrasted or named)) or relative or feasibility or contextual_tradeoff:
        result.add("compare")
    if _UNCERTAINTY_ACT.search(quote):
        result.add("uncertainty")
    return result


def identify_behavior(text, evidence):
    """Require a unique description and actual matching act in every quote."""
    behavior = description_behavior(text)
    usable = usable_evidence_records(evidence)
    if behavior and usable and all(behavior in observed_methods(row["quote"], row.get("source_content")) for row in usable):
        return behavior
    return None


def evaluate_structured_proposal(proposal, evidence_records, counters, previous=None, trace=None):
    """Legacy admission gates with opt-in structured identity/act verification.

    Category, claim safety, confidence caps, counter/retract rules and the
    three-independent-turn threshold are preserved. Source provenance remains
    the caller's responsibility; explicit invalid flags are an extra guard.
    """
    if trace is not None:
        trace.update(valid_support_turn_count=None, excluded_support_count=None,
                     behavior_key=None, evidence_record_count=len(evidence_records),
                     counter_record_count=len(counters), behavior_identification_status="not_evaluated",
                     behavior_policy=POLICY_VERSION)

    def finish(decision):
        if trace is not None:
            status = decision.get("status")
            if not decision["eligible"]:
                not_active = decision["reason"]
            elif status == "active":
                not_active = None
            elif status in {"uncertain", "revoked"}:
                not_active = "counterevidence_or_conflict"
            elif not decision.get("behavior_key"):
                not_active = "behavior_method_not_matched"
            elif trace["valid_support_turn_count"] < 3:
                not_active = "insufficient_activation_turns"
            else:
                not_active = "category_not_activatable"
            trace.update(eligible=decision["eligible"], decision_reason=decision["reason"],
                         proposed_status=status, behavior_key=decision.get("behavior_key"),
                         not_active_reason=not_active)
        return decision

    text, category, confidence = proposal.get("text"), proposal.get("category"), proposal.get("confidence")
    if not safe_self_text(text) or category not in CATEGORIES:
        return finish({"eligible": False, "reason": "unsupported_self_claim"})
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError("无效的自我认识可信度。")
    operation = proposal.get("operation", "support")
    if operation not in OPERATIONS:
        raise ValueError("无效的自我模型操作。")
    if operation in {"counter", "retract"}:
        if not counters:
            return finish({"eligible": False, "reason": "missing_counterevidence"})
        return finish({"eligible": True, "reason": "counterevidence",
                       "status": "revoked" if operation == "retract" else "uncertain",
                       "confidence": 0.0 if operation == "retract" else min(float(confidence), 0.3),
                       "behavior_key": None})
    usable = usable_evidence_records(evidence_records)
    turns = {row["turn_id"] for row in usable}
    behavior = identify_behavior(text, usable)
    claim_identity = verified_claim_identity(text, usable)
    # The observation classifier measures methods. Auto-admission additionally
    # requires the entire proposed claim to fit the bounded supported contract.
    if claim_identity is None:
        behavior = None
    if trace is not None:
        reasons = {}
        for row in evidence_records:
            reason = evidence_exclusion_reason(row)
            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1
        trace.update(valid_support_turn_count=len(turns),
                     valid_support_turn_ids=[list(turn) for turn in sorted(
                         turn for turn in turns if isinstance(turn, tuple)
                         and all(type(part) is int for part in turn))],
                     excluded_support_count=len(evidence_records) - len(usable),
                     excluded_support_reasons=reasons,
                     description_behavior=description_behavior(text),
                     claim_identity=claim_identity,
                     claim_scope_status="bounded" if claim_identity else "unverified_specific_claim",
                     behavior_identification_status="matched" if behavior else "not_matched")
    if len(turns) < 2:
        return finish({"eligible": False, "reason": "insufficient_independent_observations"})
    if _OPPOSITE_ACT.search(text) or _NEGATED_METHOD.search(text):
        return finish({"eligible": False, "reason": "contradictory_observed_action"})
    if category in {"preference", "interest"} and not behavior:
        return finish({"eligible": False, "reason": "unverified_interest_or_preference"})
    if previous and previous.get("behavior_key") and behavior and previous["behavior_key"] != behavior:
        return finish({"eligible": True, "reason": "conflicting_pattern", "status": "uncertain",
                       "confidence": min(float(confidence), 0.3), "behavior_key": None})
    status = "active" if behavior and len(turns) >= 3 and category in {"behavior", "judgment", "self_knowledge"} else "hypothesis"
    if counters:
        status = "revoked" if len({row["turn_id"] for row in counters}) >= 2 else "uncertain"
    cap = {"active": 0.8, "hypothesis": 0.5, "uncertain": 0.3, "revoked": 0.0}[status]
    return finish({"eligible": True, "reason": "observed_pattern" if behavior else "tentative_hypothesis",
                   "status": status, "confidence": min(float(confidence), cap), "behavior_key": behavior})
