import json
import unittest
from pathlib import Path

from cope_exp2.generator import generate_failure_stream, generate_router_corpus
from cope_exp2.learning import LearnerState, compute_matched_update, evaluate_state, instantiate_packets
from cope_exp2.routers import fit_all_routers, oracle_route
from cope_exp2.schema import MODULES


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config" / "exp2_reference.json").read_text())


class RoutingLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = generate_router_corpus(CONFIG, 0, 1)
        cls.routers = fit_all_routers(cls.corpus["train"], cls.corpus["validation"])

    def test_oracle_route_is_valid_and_exact(self):
        record = next(item for item in self.corpus["blind_test"] if item.gold.decision == "update")
        route = oracle_route(record.public, record.gold)
        self.assertTrue(route.valid)
        self.assertEqual(route.modules, record.gold.modules)
        self.assertEqual(route.occurrences, (record.gold.occurrence_id,))
        self.assertEqual(route.window, record.gold.window)

    def test_non_oracle_router_accepts_public_event_only(self):
        event = self.corpus["blind_test"][0].public
        route = self.routers["cope_typed"].route(event)
        self.assertTrue(route.valid)
        self.assertIn(route.decision, {"update", "no-update", "abstain"})

    def test_mismatched_packet_causes_harm(self):
        record = next(item for item in self.corpus["blind_test"] if item.gold.decision == "update")
        route = oracle_route(record.public, record.gold)
        wrong_module = next(module for module in MODULES if module not in route.modules)
        wrong_route = route.__class__(
            modules=(wrong_module,),
            occurrences=route.occurrences,
            first_violation=route.first_violation,
            window=route.window,
            target_schema=f"{wrong_module}_target_v1",
            decision="update",
            confidence=1.0,
            predicted_class=wrong_module,
        ).validate(record.public)
        packet = instantiate_packets(record.public, record.gold, wrong_route, CONFIG["schema_version"])[0]
        state = LearnerState.initialize("test", 0, 1, [4, 6, 7])
        before = state.module_ability[wrong_module]
        state.apply_packet(packet, record.public, 0.004, 0.008)
        self.assertLess(state.module_ability[wrong_module], before)
        self.assertEqual(state.harmful_updates, 1)

    def test_compute_matching_uses_equal_module_quotas(self):
        stream = generate_failure_stream(CONFIG, 0, 1, 1)
        routed = []
        for record in stream[:20]:
            route = oracle_route(record.public, record.gold)
            for packet in instantiate_packets(record.public, record.gold, route, CONFIG["schema_version"]):
                routed.append((packet, record.public))
        state = LearnerState.initialize("oracle", 0, 1, [4, 6, 7])
        summary = compute_matched_update(
            state=state,
            routed=routed,
            quota=8,
            learning_rate=0.004,
            harm_rate=0.008,
            replay_rate=0.0001,
        )
        self.assertEqual(summary["optimizer_steps_this_round"], 32)
        self.assertTrue(all(state.optimizer_steps[module] == 8 for module in MODULES))

    def test_frozen_evaluation_suite_uses_common_random_numbers_across_checkpoints(self):
        state = LearnerState.initialize("no_adaptation", 0, 1, [4, 6, 7])
        checkpoint_zero = evaluate_state(
            state=state, seed=CONFIG["seed"], heldout_task=1, checkpoint=0, source_tasks=[4, 6, 7]
        )
        checkpoint_six = evaluate_state(
            state=state, seed=CONFIG["seed"], heldout_task=1, checkpoint=6, source_tasks=[4, 6, 7]
        )
        self.assertEqual(
            [item.success for item in checkpoint_zero],
            [item.success for item in checkpoint_six],
        )


if __name__ == "__main__":
    unittest.main()
