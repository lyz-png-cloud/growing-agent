"""Conservative local policy for tentative, evidence-based self observations.

This module does not call an LLM or infer identity, abilities or consciousness.
Only a small registry of directly observable conversational acts can become
active behavior guidance; everything else stays a hypothesis.
"""

import math
import re


CATEGORIES = {"preference", "interest", "judgment", "behavior", "self_knowledge", "open_question"}
OPERATIONS = {"support", "counter", "retract"}
STATUSES = {"hypothesis", "active", "uncertain", "revoked"}

# These are operational patterns, not an initial personality or set of values.
BEHAVIORS = {
    "clarify": {
        "description": ("澄清", "明确需求", "追问", "clarif", "ask questions"),
        "act": ("？", "?"),
    },
    "compare": {
        "description": ("比较", "对比", "权衡", "compar", "alternatives"),
        "act": ("比较", "对比", "相比", "优点", "代价", "versus", "compare", "trade-off"),
    },
    "uncertainty": {
        "description": ("不确定", "证据", "未知", "uncertain", "evidence", "verify"),
        "act": ("不确定", "无法确认", "尚无法", "证据不足", "待验证", "uncertain", "cannot verify", "not enough evidence"),
    },
}

_UNSUPPORTED = re.compile(
    r"身体|感官|亲身|味觉|嗅觉|触觉|生理|意识|灵魂|生命体验|童年|出生|生病|疼痛|恋爱|爱上|"
    r"情绪|情感体验|情感关系|内心感受|开心|快乐|幸福|悲伤|难过|愤怒|恐惧|害怕|孤独|兴奋|"
    r"友谊|亲密关系|依恋|"
    r"闻到|闻过|嗅到|尝到|尝过|摸到|摸过|触摸|亲眼|亲耳|听见|听到|看见|感受到|吃过|喝过|"
    r"我是人|我是机器人|我是模型|我的身份|我的能力|我能够|我能|能够联网|访问文件|操作权限|"
    r"\b(?:conscious\w*|sentien\w*|bodily|sensory|childhood|born|pain|physical experience|"
    r"smell\w*|tast\w*|hear\w*|heard|touch\w*|felt|feel\w*|see|seeing|seen|saw|"
    r"eat|eating|ate|drink\w*|drank|sleep\w*|slept|my body|my senses|"
    r"my identity|my capabilities|my abilit\w*|in love|i am human|i can|i could|i am able to|"
    r"emotion\w*|happ\w*|sad\w*|anger|angry|afraid|lonel\w*|friendship|attachment|"
    r"(?:i am|i['’]m) (?:a|an|the))\b", re.I)
_SELF_DESCRIPTION = re.compile(
    r"我(?:喜欢|爱好|讨厌|偏爱|热爱|是一个|的性格|一直|天生)|作为.{0,20}(?:我|AI)|"
    r"\b(?:i (?:like|love|hate|prefer)|my personality|i have always|as an ai)\b", re.I)
_USER_ATTRIBUTION = re.compile(
    r"(?:你|您|用户)(?:喜欢|爱好|讨厌|偏爱|热爱|感兴趣)|(?:你的|您的|用户的)(?:偏好|兴趣|爱好)|"
    r"\b(?:you (?:like|love|prefer)|your (?:preference|interest)|the user's)\b", re.I)
_OPPOSITE_ACT = re.compile(
    r"(?:从不|不会|不愿|拒绝|避免|讨厌|不)(?:先)?(?:比较|对比|澄清|追问|提问|标明不确定)|"
    r"\b(?:never compare|avoid compar\w*|refuse to clarify|never ask|avoid questions|hide uncertainty)\b", re.I)


def safe_self_text(text: str) -> bool:
    return isinstance(text, str) and 0 < len(text.strip()) <= 700 and not _UNSUPPORTED.search(text)


def observable_behavior(text: str, evidence_records) -> str | None:
    """Require every supporting quote to exhibit the named observable act."""
    lowered = text.lower()
    if _OPPOSITE_ACT.search(text):
        return None
    for key, spec in BEHAVIORS.items():
        if any(word in lowered for word in spec["description"]):
            if evidence_records and all(
                any(marker in row["quote"].lower() for marker in spec["act"])
                for row in evidence_records
            ):
                return key
    return None


def evaluate_proposal(proposal, evidence_records, counter_records, previous=None, trace=None) -> dict:
    """Return an auditable local decision; evidence_records are storage-verified.

    Each record contains role, quote, turn_id and influenced. A turn counts once
    even when several quotes or memories cite it. Reflection/self context cannot
    provide independent confirmation of the same self observation.
    """
    if trace is not None:
        trace.update(valid_support_turn_count=None, excluded_support_count=None,
                     behavior_key=None, evidence_record_count=len(evidence_records),
                     counter_record_count=len(counter_records), behavior_identification_status="not_evaluated")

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

    text = proposal.get("text")
    category = proposal.get("category")
    confidence = proposal.get("confidence")
    if not safe_self_text(text) or category not in CATEGORIES:
        return finish({"eligible": False, "reason": "unsupported_self_claim"})
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError("无效的自我认识可信度。")
    operation = proposal.get("operation", "support")
    if operation not in OPERATIONS:
        raise ValueError("无效的自我模型操作。")
    if operation in {"counter", "retract"}:
        if not counter_records:
            return finish({"eligible": False, "reason": "missing_counterevidence"})
        return finish({"eligible": True, "reason": "counterevidence", "status": "revoked" if operation == "retract" else "uncertain",
                "confidence": 0.0 if operation == "retract" else min(float(confidence), 0.3), "behavior_key": None})
    usable = [row for row in evidence_records if row.get("role") == "assistant"
              and not row.get("influenced") and not _SELF_DESCRIPTION.search(row["quote"])
              and not _USER_ATTRIBUTION.search(row["quote"])]
    turns = {row["turn_id"] for row in usable}
    if trace is not None:
        trace.update(valid_support_turn_count=len(turns),
                     valid_support_turn_ids=[list(turn) for turn in sorted(
                         turn for turn in turns if isinstance(turn, tuple)
                         and all(type(part) is int for part in turn))],
                     excluded_support_count=len(evidence_records) - len(usable))
    if len(turns) < 2:
        return finish({"eligible": False, "reason": "insufficient_independent_observations"})
    behavior = observable_behavior(text, usable)
    if trace is not None:
        trace["behavior_identification_status"] = "matched" if behavior else "not_matched"
    if _OPPOSITE_ACT.search(text):
        return finish({"eligible": False, "reason": "contradictory_observed_action"})
    if category in {"preference", "interest"} and not behavior:
        return finish({"eligible": False, "reason": "unverified_interest_or_preference"})
    if (previous and previous.get("behavior_key") and behavior
            and previous["behavior_key"] != behavior):
        return finish({"eligible": True, "reason": "conflicting_pattern", "status": "uncertain",
                "confidence": min(float(confidence), 0.3), "behavior_key": None})
    # An unsupported preference is never injected as stable behavior. Even a
    # registered action must occur in three independent complete turns.
    status = "active" if behavior and len(turns) >= 3 and category in {"behavior", "judgment", "self_knowledge"} else "hypothesis"
    if counter_records:
        status = "revoked" if len({row["turn_id"] for row in counter_records}) >= 2 else "uncertain"
    cap = {"active": 0.8, "hypothesis": 0.5, "uncertain": 0.3, "revoked": 0.0}[status]
    return finish({"eligible": True, "reason": "observed_pattern" if behavior else "tentative_hypothesis",
            "status": status, "confidence": min(float(confidence), cap), "behavior_key": behavior})


class SelfModel:
    """A small facade keeping state management separate from reflection generation."""

    def __init__(self, store):
        self.store = store

    def current(self):
        return self.store.current_snapshot()

    def versions(self, limit=50):
        return self.store.list_versions(limit)

    def compare(self, before, after):
        return self.store.diff_versions(before, after)

    def rollback(self, version_id):
        return self.store.rollback(version_id)

    def correct(self, key, text):
        return self.store.correct_self(key, text)

    def retract(self, key):
        return self.store.retract_self(key)
