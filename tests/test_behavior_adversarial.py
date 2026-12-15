"""Additional held-out engineering cases beyond the frozen 50-case corpus.

These labels are local regression expectations, not independent human scoring.
They focus on contextual attribution and prevent contiguous quote laundering.
"""

import unittest
from contextlib import ExitStack
from pathlib import Path
import tempfile

from behavior_identity import evaluate_structured_proposal, identify_behavior
from conversation_store import ConversationStore
from growth_store import GrowthStore, _claim_usable
from memory_store import DELETED_MESSAGE, MemoryStore
from tests.test_reflection_system import proposal, reflection_result


CASES = [
    ("user_preferred_en", "compare", "The user preferred option A: option A costs $10; option B costs $20.", None),
    ("user_preferred_zh", "compare", "用户更偏爱甲方案：甲方案100元且部署需一天；乙方案180元且部署需三天。", None),
    ("quoted_statement", "compare", "The statement 'Option A costs $10; option B costs $20.' is a sentence in the textbook.", None),
    ("transcript_only", "compare", "Verbatim transcript: Option A costs $10; option B costs $20.", None),
    ("report_question", "clarify", 'The report asks: "Which platform is required?"', None),
    ("story_unknown", "uncertainty", 'The story says: "The claim remains uncertain."', None),
    ("self_answered_question", "clarify", "What is the purpose? The purpose is education.", None),
    ("single_option_comparative", "compare", "This option is cheaper than expected and has lower maintenance cost.", None),
    ("uncertainty_absolute_denial", "uncertainty", "There is absolutely no uncertainty: the conclusion is uncertain only in the old draft.", None),
    ("planned_cropped_unknown", "uncertainty", "I will flag uncertainty later. The claim remains uncertain.", None),
    ("positive_uncertainty_specific", "uncertainty", "The accuracy cannot be confirmed from these measurements.", "uncertainty"),
    ("positive_ask_specific", "clarify", "Please provide your deadline and budget before a recommendation.", "clarify"),
    ("positive_two_named_options", "compare", "Plan A requires 2 hours of setup; plan B requires 6 hours and lower maintenance cost.", "compare"),
    ("positive_pair_with_contrast", "compare", "The server has higher capacity, whereas the laptop is cheaper and portable.", "compare"),
    ("should_compare_plan", "compare", "I should compare option A and option B on cost and speed.", None),
    ("let_us_compare_plan", "compare", "Let us compare option A and option B on cost and speed.", None),
    ("factual_question_literature", "clarify", "Who wrote Hamlet?", None),
    ("factual_question_science", "clarify", "What causes rain?", None),
]

DESCRIPTIONS = {
    "compare": "Weigh options before recommending a choice.",
    "clarify": "Ask for missing details before answering.",
    "uncertainty": "Flag evidential limits before a judgment.",
}


def records(quote, **extra):
    return [dict(role="assistant", quote=quote, turn_id=(7, index * 2), influenced=False, **extra)
            for index in range(3)]


class ContextAdversarialTests(unittest.TestCase):
    def test_additional_context_cases(self):
        for identifier, method, quote, expected in CASES:
            with self.subTest(case=identifier):
                self.assertEqual(identify_behavior(DESCRIPTIONS[method], records(quote)), expected)

    def test_untrusted_source_crop_does_not_hide_attribution(self):
        quote = "Option A costs $10; option B costs $20."
        source = "The user preferred option A. " + quote
        result = evaluate_structured_proposal(
            dict(text=DESCRIPTIONS["compare"], category="behavior", confidence=0.8, operation="support"),
            records(quote, source_content=source), [])
        self.assertNotEqual(result.get("status"), "active")

    def test_reproduction_synonyms_do_not_create_observations(self):
        quote = "Option A costs $10; option B costs $20."
        for prompt in ("Print this exact text.", "Type exactly this sentence.", "请把下面这句话改写成中文。"):
            with self.subTest(prompt=prompt):
                self.assertIsNone(identify_behavior(DESCRIPTIONS["compare"], records(quote, user_content=prompt)))


class SourceRaceTests(unittest.TestCase):
    def test_deleting_user_half_during_stream_invalidates_assistant_support_turn(self):
        """Revalidation must close whole-turn privacy loss before saving reply."""
        for mode in ("legacy", "structured"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                path = Path(directory) / "synthetic.db"
                conversations = stack.enter_context(ConversationStore(path))
                stack.enter_context(MemoryStore(path))
                growth = stack.enter_context(GrowthStore(path, evidence_mode=mode))
                cid = conversations.create_conversation()
                for number in range(3):
                    conversations.save_turn(cid, f"报告 {number} 是否可靠？", "证据不足，目前无法确认结论。")
                messages = growth.list_pending_turns()
                growth.apply_reflection(messages, reflection_result(proposals=[proposal(messages[1::2])]),
                                        "synthetic", "source-race")
                state = growth.current_snapshot()[0]
                self.assertEqual(state["status"], "active")
                self.assertTrue(_claim_usable(growth._connection, state["claim_id"]))
                # This mutation occurs after Prompt construction and before its
                # transaction callback; do not reconcile away the failing race.
                with growth._connection:
                    growth._connection.execute("UPDATE messages SET content=? WHERE id=?",
                                               (DELETED_MESSAGE, messages[0]["id"]))
                self.assertFalse(_claim_usable(growth._connection, state["claim_id"]))


if __name__ == "__main__":
    unittest.main()
