import json
import unittest
from pathlib import Path

from cope_exp2.generator import generate_failure_stream, generate_router_corpus, validate_stream


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config" / "exp2_reference.json").read_text())


class GeneratorTests(unittest.TestCase):
    def test_stream_has_exact_registered_balance(self):
        stream = generate_failure_stream(CONFIG, fold=0, heldout_task=1, stream_seed=1)
        report = validate_stream(CONFIG, stream)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(len(stream), 720)
        self.assertGreaterEqual(report["matched_pair_fraction"], 0.25)
        self.assertGreaterEqual(report["cross_skill_positive_fraction"], 0.25)
        self.assertGreaterEqual(report["repeated_editor_planner_fraction"], 0.5)

    def test_generator_is_deterministic(self):
        first = generate_failure_stream(CONFIG, 1, 4, 2)
        second = generate_failure_stream(CONFIG, 1, 4, 2)
        self.assertEqual(first, second)

    def test_public_contract_excludes_gold_fields(self):
        record = generate_failure_stream(CONFIG, 0, 1, 1)[0]
        public = record.public.public_dict()
        for field in (
            "cause",
            "gold_modules",
            "gold_occurrence_id",
            "first_violation",
            "gold_window",
            "target_schema",
        ):
            self.assertNotIn(field, public)

    def test_router_corpus_sizes_and_task_isolation(self):
        corpus = generate_router_corpus(CONFIG, 0, heldout_task=1)
        self.assertEqual({key: len(value) for key, value in corpus.items()}, {
            "train": 1500,
            "validation": 300,
            "blind_test": 300,
        })
        self.assertTrue(all(record.public.task_id != 1 for rows in corpus.values() for record in rows))


if __name__ == "__main__":
    unittest.main()

