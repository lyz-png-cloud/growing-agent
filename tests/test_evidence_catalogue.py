"""Offline provenance and anti-cropping checks for experimental evidence IDs."""

import copy
from dataclasses import FrozenInstanceError
import unittest

from evidence_catalogue import EvidenceCatalogue, MAX_QUOTE_CHARS, WINDOW_POLICY
from reflection_models import ReflectionError


def turn(user="请澄清尚未提供的预算。", assistant="请告诉我预算与截止日期。", first_id=1,
         conversation_id=1, first_position=1):
    return [dict(id=first_id, conversation_id=conversation_id, position=first_position,
                 role="user", content=user, created_at="2026-10-12T00:00:00+00:00",
                 injected_growth=False),
            dict(id=first_id + 1, conversation_id=conversation_id, position=first_position + 1,
                 role="assistant", content=assistant, created_at="2026-10-12T00:00:01+00:00",
                 injected_growth=False)]


class EvidenceCatalogueTests(unittest.TestCase):
    def setUp(self):
        self.messages = turn()
        self.catalogue = EvidenceCatalogue(self.messages, "synthetic-test-db-v1")
        self.assistant_entry = self.catalogue.entries[1]

    def test_both_roles_are_selectable_and_exactly_resolve(self):
        self.assertEqual(self.catalogue.window_policy, WINDOW_POLICY)
        self.assertEqual(self.catalogue.omissions, [])
        self.assertRegex(self.catalogue.snapshot_sha256, r"^[0-9a-f]{64}$")
        for row, entry in zip(self.messages, self.catalogue.entries):
            self.assertEqual(set(entry), {"id", "message_id", "start", "end", "quote"})
            self.assertRegex(entry["id"], r"^egra1:[0-9a-f]{64}$")
            self.assertEqual((entry["start"], entry["end"]), (0, len(row["content"])))
            self.assertEqual(self.catalogue.resolve(entry["id"], self.messages),
                             {"message_id": row["id"], "quote": row["content"]})

    def test_unicode_markdown_and_punctuation_are_never_normalized(self):
        content = "**不推荐**Ａ；若预算≥€20，则比较方案。\n🙂 e\u0301 / é \\div 中文?"
        sources = turn(assistant=content)
        cat = EvidenceCatalogue(sources, "unicode")
        entry = cat.entries[1]
        self.assertEqual(entry["end"], len(content))
        self.assertNotEqual(len(content), len(content.encode("utf-8")))
        self.assertEqual(cat.resolve(entry["id"], sources)["quote"], content)

    def test_dictionary_key_order_is_canonical_but_batch_order_is_bound(self):
        same = [dict(reversed(list(row.items()))) for row in self.messages]
        recreated = EvidenceCatalogue(same, "synthetic-test-db-v1")
        self.assertEqual(recreated.entries, self.catalogue.entries)
        self.assertEqual(recreated.snapshot_sha256, self.catalogue.snapshot_sha256)
        self.catalogue.resolve(self.assistant_entry["id"], same)
        messages = self.messages + turn(first_id=3, first_position=3)
        cat = EvidenceCatalogue(messages, "order")
        reordered = messages[2:] + messages[:2]
        with self.assertRaises(ReflectionError):
            cat.resolve(cat.entries[1]["id"], reordered)

    def test_cross_namespace_and_cross_batch_ids_cannot_be_reused(self):
        other = EvidenceCatalogue(self.messages, "other-isolated-db")
        added = EvidenceCatalogue(self.messages + turn(first_id=3, first_position=3),
                                  "synthetic-test-db-v1")
        for cat in (other, added):
            self.assertNotEqual(cat.snapshot_sha256, self.catalogue.snapshot_sha256)
            self.assertNotEqual(cat.entries[1]["id"], self.assistant_entry["id"])
            with self.assertRaises(ReflectionError):
                cat.resolve(self.assistant_entry["id"], self.messages)

    def test_every_required_message_version_field_changes_the_batch(self):
        changes = {"id": 20, "conversation_id": 9, "position": 9,
                   "role": "user", "created_at": "2026-10-12T00:00:02+00:00",
                   "content": "原文已纠正。", "injected_growth": True}
        for role_index in (0, 1):
            for field, value in changes.items():
                with self.subTest(role_index=role_index, field=field):
                    sources = copy.deepcopy(self.messages)
                    sources[role_index][field] = ("assistant" if role_index == 0 else "user") if field == "role" else value
                    with self.assertRaises(ReflectionError):
                        self.catalogue.resolve(self.assistant_entry["id"], sources)

    def test_extra_nested_fields_are_deeply_bound_and_caller_mutation_cannot_rebind(self):
        sources = turn()
        sources[0]["source_version"] = {"privacy": ["allowed"], "revision": 1}
        original = copy.deepcopy(sources)
        cat = EvidenceCatalogue(sources, "nested")
        entry_id = cat.entries[1]["id"]
        sources[0]["source_version"]["privacy"][0] = "blocked"
        with self.assertRaises(ReflectionError):
            cat.resolve(entry_id, sources)
        self.assertEqual(cat.resolve(entry_id, original)["quote"], original[1]["content"])

    def test_new_id_binds_changes_to_user_and_unselected_sources(self):
        for field, value in (("content", "预算已撤销。"), ("created_at", "new-revision")):
            changed = copy.deepcopy(self.messages)
            changed[0][field] = value
            new = EvidenceCatalogue(changed, "synthetic-test-db-v1")
            self.assertNotEqual(new.entries[1]["id"], self.assistant_entry["id"])
        messages = self.messages + turn(first_id=3, first_position=3)
        spans = [{"message_id": 2, "start": 0, "end": len(messages[1]["content"])}]
        old = EvidenceCatalogue(messages, "unselected", spans)
        changed = copy.deepcopy(messages)
        changed[3]["content"] = "另一来源的纠正。"
        new = EvidenceCatalogue(changed, "unselected", spans)
        self.assertNotEqual(old.entries[0]["id"], new.entries[0]["id"])
        with self.assertRaises(ReflectionError):
            old.resolve(old.entries[0]["id"], changed)

    def test_deleted_user_half_and_duplicate_ids_fail(self):
        variants = [self.messages[1:], [self.messages[0]],
                    self.messages + copy.deepcopy(self.messages)]
        duplicate = copy.deepcopy(self.messages)
        duplicate[1]["id"] = duplicate[0]["id"]
        variants.append(duplicate)
        for sources in variants:
            with self.subTest(size=len(sources)):
                with self.assertRaises(ReflectionError):
                    EvidenceCatalogue(sources, "bad")
                with self.assertRaises(ReflectionError):
                    self.catalogue.resolve(self.assistant_entry["id"], sources)

    def test_missing_pair_metadata_role_or_nonadjacent_position_fails(self):
        variants = []
        for field in ("id", "conversation_id", "position", "role", "content", "created_at"):
            sources = copy.deepcopy(self.messages)
            del sources[0][field]
            variants.append(sources)
        for field, value in (("position", 4), ("conversation_id", 2), ("role", "system")):
            sources = copy.deepcopy(self.messages)
            sources[1][field] = value
            variants.append(sources)
        variants.append(list(reversed(self.messages)))
        for sources in variants:
            with self.assertRaises(ReflectionError):
                EvidenceCatalogue(sources, "bad")

    def test_overlapping_positions_between_different_ids_fail(self):
        sources = self.messages + turn(first_id=5)
        with self.assertRaises(ReflectionError):
            EvidenceCatalogue(sources, "bad")

    def test_forged_malformed_and_other_versions_fail_without_source_leaks(self):
        ids = ["egra1:" + "0" * 64, "egra2:" + self.assistant_entry["id"][6:],
               "", None, 2, {}, [self.assistant_entry["id"]]]
        for evidence_id in ids:
            with self.subTest(kind=type(evidence_id).__name__):
                with self.assertRaises(ReflectionError) as error:
                    self.catalogue.resolve(evidence_id, self.messages)
                self.assertNotIn(self.messages[1]["content"], str(error.exception))

    def test_entries_and_resolved_records_are_detached_from_immutable_state(self):
        entry = self.catalogue.entries[1]
        entry["id"], entry["start"], entry["end"], entry["quote"] = "forged", 3, 4, "changed"
        resolved = self.catalogue.resolve(self.assistant_entry["id"], self.messages)
        resolved["quote"] = "changed"
        self.assertEqual(self.catalogue.entries[1], self.assistant_entry)
        self.assertEqual(self.catalogue.resolve(self.assistant_entry["id"], self.messages)["quote"],
                         self.messages[1]["content"])
        with self.assertRaises(FrozenInstanceError):
            self.catalogue._snapshot = b"replacement"
        with self.assertRaises(TypeError):
            self.catalogue._entry_map[self.assistant_entry["id"]] = None

    def test_long_messages_are_omitted_whole_and_boundary_is_exact(self):
        for length in (1000, 1001, 1106):
            sources = turn(assistant="不" + "x" * (length - 1))
            cat = EvidenceCatalogue(sources, "long")
            if length <= MAX_QUOTE_CHARS:
                self.assertEqual(cat.entries[1]["quote"], sources[1]["content"])
                self.assertEqual(cat.omissions, [])
            else:
                self.assertEqual([e["message_id"] for e in cat.entries], [1])
                self.assertEqual(cat.omissions, [{"message_id": 2, "content_characters": length,
                                                "reason": "full_message_over_quote_limit"}])
                self.assertNotIn("quote", cat.omissions[0])

    def test_all_long_sources_give_empty_catalogue_and_copy_safe_omissions(self):
        sources = turn(user="u" * 1001, assistant="a" * 1106)
        cat = EvidenceCatalogue(sources, "all-long")
        self.assertEqual(cat.entries, [])
        omitted = cat.omissions
        omitted[0]["message_id"] = 999
        self.assertEqual(cat.omissions[0]["message_id"], 1)

    def test_explicit_full_spans_match_auto_ids_without_increasing_support(self):
        spans = [{"message_id": row["id"], "start": 0, "end": len(row["content"])}
                 for row in self.messages]
        explicit = EvidenceCatalogue(self.messages, "synthetic-test-db-v1", spans)
        self.assertEqual(explicit.entries, self.catalogue.entries)
        selected = EvidenceCatalogue(self.messages, "synthetic-test-db-v1", [spans[1]])
        self.assertEqual(selected.entries, [self.assistant_entry])
        self.assertEqual(EvidenceCatalogue(self.messages, "empty-choice", []).entries, [])

    def test_any_offset_cropping_negation_condition_or_tail_is_rejected(self):
        content = "若预算不足，不推荐方案A。仅在预算足够时才考虑A。"
        sources = turn(assistant=content)
        for start, end in ((1, len(content)), (content.index("推荐"), len(content)),
                           (0, len(content) - 1), (0, 0), (-1, len(content)),
                           (0, len(content) + 1), (True, len(content))):
            with self.subTest(start=start, end=end):
                with self.assertRaises(ReflectionError):
                    EvidenceCatalogue(sources, "anti-crop",
                                      [{"message_id": 2, "start": start, "end": end}])

    def test_duplicate_unknown_or_extended_spans_fail(self):
        full = {"message_id": 2, "start": 0, "end": len(self.messages[1]["content"])}
        variants = [[full, full], [{**full, "message_id": 999}],
                    [{**full, "quote": self.messages[1]["content"]}],
                    [{"message_id": 2, "start": 0}], (full,), {2: (0, full["end"])}]
        for spans in variants:
            with self.assertRaises(ReflectionError):
                EvidenceCatalogue(self.messages, "bad-spans", spans)
        with self.assertRaises(ReflectionError):
            EvidenceCatalogue(turn(assistant="a" * 1001), "long-span",
                              [{"message_id": 2, "start": 0, "end": 1000}])

    def test_complete_pair_in_another_conversation_is_not_implicit_cross_pair(self):
        sources = self.messages + turn(first_id=3, conversation_id=2)
        cat = EvidenceCatalogue(sources, "multiple-conversations")
        self.assertEqual(len(cat.entries), 4)
        self.assertEqual(cat.resolve(cat.entries[3]["id"], sources)["message_id"], 4)

    def test_unsupported_json_values_bad_namespace_and_budgets_fail_safely(self):
        for namespace in ("", " ", None, 2, "x" * 1025, "a\x00b"):
            with self.assertRaises(ReflectionError):
                EvidenceCatalogue(self.messages, namespace)
        variants = [[], self.messages * 9, tuple(self.messages)]
        for field, value in (("id", True), ("position", False), ("conversation_id", 0),
                             ("created_at", ""), ("content", " \n"), ("content", "secret\x00text"),
                             ("injected_growth", 1), ("role", []), ("private_extra", float("nan")),
                             ("private_extra", ("tuple",)), ("private_extra", {1: "coercion"}),
                             ("private_extra", object()), ("content", "\ud800")):
            sources = copy.deepcopy(self.messages)
            sources[0][field] = value
            variants.append(sources)
        recursive = copy.deepcopy(self.messages)
        recursive[0]["recursive"] = recursive
        variants.append(recursive)
        for sources in variants:
            with self.assertRaises(ReflectionError) as error:
                EvidenceCatalogue(sources, "bad-json")
            self.assertNotIn("secret", str(error.exception))


if __name__ == "__main__":
    unittest.main()
