"""Tests for ``distensor.graph.name_map``."""

from __future__ import annotations

from absl.testing import absltest

from distensor.graph.name_map import NameMap, sanitize


class SanitizeTest(absltest.TestCase):
    def test_replaces_dots(self) -> None:
        self.assertEqual(sanitize("blocks.0.attn.q_proj"), "blocks__0__attn__q_proj")

    def test_idempotent_on_clean_names(self) -> None:
        self.assertEqual(sanitize("embed"), "embed")


class NameMapTest(absltest.TestCase):
    def test_round_trip(self) -> None:
        names = ["embed", "blocks.0.attn.q_proj", "blocks.1.mlp.down"]
        nm = NameMap(names)
        for n in names:
            self.assertEqual(nm.original(nm.safe(n)), n)

    def test_distinguishes_dotted_from_underscored(self) -> None:
        # blocks.0.q_proj sanitizes to blocks__0__q_proj.
        # blocks.0_q.proj sanitizes to blocks__0_q__proj.
        # The double-underscore separator keeps these distinct.
        nm = NameMap(["blocks.0.q_proj", "blocks.0_q.proj"])
        self.assertNotEqual(nm.safe("blocks.0.q_proj"), nm.safe("blocks.0_q.proj"))

    def test_rejects_double_underscore_in_input(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            NameMap(["already__sanitized"])
        self.assertIn("__", str(ctx.exception))

    def test_duplicate_input_is_idempotent(self) -> None:
        nm = NameMap(["blocks.0", "blocks.0"])
        self.assertEqual(len(nm), 1)

    def test_unknown_lookup_raises(self) -> None:
        nm = NameMap(["embed"])
        with self.assertRaises(KeyError):
            nm.safe("missing")
        with self.assertRaises(KeyError):
            nm.original("missing")

    def test_contains_and_len(self) -> None:
        nm = NameMap(["a", "b.c"])
        self.assertIn("a", nm)
        self.assertIn("b__c", nm)
        self.assertNotIn("missing", nm)
        self.assertEqual(len(nm), 2)


if __name__ == "__main__":
    absltest.main()
