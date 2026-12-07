"""Check residual continuation, symmetry, optimizer reload and exact route clipping."""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import train_sac_body_control as body
from stable_baselines3.common.logger import configure

np, torch = body.np, body.torch
gym = body.city.junction.gym


class SpaceOnlyEnv(gym.Env):
    observation_space = gym.spaces.Box(-1., 1., (24,), dtype=np.float32)
    action_space = gym.spaces.Box(-1., 1., (2,), dtype=np.float32)


class BodyControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.samples = np.random.default_rng(19).uniform(-1., 1., (256, 24)).astype(np.float32)

    def make_model(self):
        return body.resume_model(body.BASE_MODEL, SpaceOnlyEnv(), 19)

    def test_resume_preserves_actions_distribution_counters_and_optimizer_scope(self):
        model, baseline = self.make_model()
        self.assertIsInstance(model, body.BodySAC)
        self.assertEqual(model.num_timesteps, 10_000)
        self.assertEqual(model._n_updates, 2_435)
        self.assertEqual(model.learning_starts, 10_000 + body.WARMUP_STEPS)
        self.assertEqual(model.body_control_parent_timesteps, 44_000)
        self.assertEqual(model.body_control_parent_updates, 11_000)
        np.testing.assert_array_equal(model.predict(self.samples, deterministic=True)[0],
                                      baseline.predict(self.samples, deterministic=True)[0])
        observations = torch.from_numpy(self.samples)
        with torch.no_grad():
            for expected, actual in zip(baseline.actor.get_action_dist_params(observations)[:2],
                                        model.actor.get_action_dist_params(observations)[:2]):
                self.assertTrue(torch.equal(expected, actual))
        body.assert_frozen(model, body.frozen_state(model))
        self.assertTrue(all(parameter.requires_grad for parameter in model.critic.parameters()))

    def test_residual_is_bounded_odd_and_leaves_pedal_exact(self):
        model, baseline = self.make_model()
        with torch.no_grad():
            model.actor.mu.residual[-1].weight.normal_(0., 3.)
            observations = torch.from_numpy(self.samples)
            mirrored = observations.clone()
            mirrored[:, :6] *= torch.tensor(body.MIRROR)
            correction = model.actor.mu.correction(observations)
            self.assertTrue(torch.equal(correction, -model.actor.mu.correction(mirrored)))
            self.assertLessEqual(float(correction.abs().max()), body.RESIDUAL_LIMIT + 1e-7)
            self.assertTrue(torch.equal(model.actor.mu(observations)[:, 1], baseline.actor.mu(observations)[:, 1]))
            self.assertTrue(torch.equal(observations[:, 2], mirrored[:, 2]))

    def test_warmup_samples_inherited_policy_instead_of_random_actions(self):
        model, baseline = self.make_model()
        model._last_obs = self.samples[:1]
        torch.manual_seed(101)
        expected = baseline.predict(model._last_obs, deterministic=False)[0]
        with patch.object(model.action_space, "sample", side_effect=AssertionError("Random warmup action")):
            torch.manual_seed(101)
            actual, _ = model._sample_action(learning_starts=256)
        np.testing.assert_array_equal(actual, expected)

    def test_sac_updates_only_residual_and_critics_and_reloads_optimizers(self):
        model, baseline = self.make_model()
        before = body.frozen_state(model)
        critic_before = {key: value.clone() for key, value in model.critic.state_dict().items()}
        residual_before = {key: value.clone() for key, value in model.actor.mu.residual.state_dict().items()}
        actions = baseline.predict(self.samples, deterministic=True)[0]
        for index in range(128):
            model.replay_buffer.add(self.samples[index:index + 1], self.samples[index + 1:index + 2],
                                    actions[index:index + 1], np.array([0.2], np.float32),
                                    np.array([False]), [{}])
        model.set_logger(configure(format_strings=[]))
        model.train(gradient_steps=3, batch_size=32)
        body.assert_frozen(model, before)
        self.assertTrue(any(not torch.equal(value, model.critic.state_dict()[key])
                            for key, value in critic_before.items()))
        self.assertTrue(any(not torch.equal(value, model.actor.mu.residual.state_dict()[key])
                            for key, value in residual_before.items()))
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "body.zip"
            model.save(checkpoint)
            loaded = body.SAC.load(checkpoint, env=SpaceOnlyEnv(), device="cpu")
            body.assert_frozen(loaded, before)
            np.testing.assert_array_equal(model.predict(self.samples, deterministic=True)[0],
                                          loaded.predict(self.samples, deterministic=True)[0])
            for original, restored in ((model.actor.optimizer, loaded.actor.optimizer),
                                       (model.critic.optimizer, loaded.critic.optimizer),
                                       (model.ent_coef_optimizer, loaded.ent_coef_optimizer)):
                old, new = original.state_dict(), restored.state_dict()
                self.assertEqual(old["param_groups"], new["param_groups"])
                self.assertEqual(old["state"].keys(), new["state"].keys())
                for parameter, state in old["state"].items():
                    for key, value in state.items():
                        self.assertTrue(torch.equal(value, new["state"][parameter][key]))
            loaded.replay_buffer = model.replay_buffer
            loaded.set_logger(configure(format_strings=[]))
            loaded.train(gradient_steps=1, batch_size=32)
            body.assert_frozen(loaded, before)
            resumed, _ = body.resume_model(checkpoint, SpaceOnlyEnv(), 19, warmup_steps=64)
            self.assertIsInstance(resumed, body.BodySAC)
            self.assertEqual(resumed.learning_starts, model.num_timesteps + 64)
            self.assertEqual(resumed._n_updates, model._n_updates)
            self.assertEqual(resumed.body_control_parent_timesteps, 44_000)
            self.assertEqual(resumed.body_control_parent_updates, 11_000)
            body.assert_frozen(resumed, before)

    def test_clipping_keeps_geometry_widths_and_shifted_signals(self):
        plan = body.route.RoutePlan(
            lane_ids=("a", "b", "c"), edge_ids=("A", "B", "C"),
            points=np.array([[0., 0.], [10., 0.], [10., 10.], [20., 10.]]),
            segment_speeds=np.array([10., 9., 8.]), segment_widths=np.array([3.2, 3.4, 3.6]),
            length_m=30., signals=((3., "before", 0), (7., "one", 1), (21., "two", 2), (29., "after", 3)),
            lane_changes=((3., 12., "a", "b"), (23., 28., "b", "c")))
        clipped = body.clip_plan(plan, 5., 25.)
        np.testing.assert_array_equal(clipped.points, [[5., 0.], [10., 0.], [10., 10.], [15., 10.]])
        np.testing.assert_array_equal(clipped.segment_widths, plan.segment_widths)
        np.testing.assert_array_equal(clipped.segment_speeds, plan.segment_speeds)
        self.assertEqual(clipped.signals, ((2., "one", 1), (16., "two", 2)))
        self.assertEqual(clipped.lane_changes, ((0., 7., "a", "b"), (18., 20., "b", "c")))
        self.assertEqual(clipped.length_m, 20.)

    def test_training_penalty_is_modest_and_runtime_termination_is_inherited(self):
        self.assertEqual(body.clearance_penalty(0.3), 0.)
        self.assertAlmostEqual(body.clearance_penalty(0.1), 0.05)
        self.assertAlmostEqual(body.clearance_penalty(-0.5), 0.2)
        self.assertEqual(body.clearance_penalty(0., weight=0.), 0.)
        self.assertIs(body.BodyWindowEnv.done_function, body.ottawa.OttawaEnv.done_function)

    def test_curriculum_uses_only_feasible_development_routes(self):
        env = body.BodyWindowEnv()
        try:
            ids = {window.route_id for window in env.windows}
            self.assertEqual(len(ids), 8)
            self.assertTrue(all(name.startswith("dev_") for name in ids))
            self.assertEqual([row["route_id"] for row in env.rejected_routes], ["dev_long_02"])
            self.assertEqual(len(env.windows), 40)
            for window in env.windows:
                self.assertAlmostEqual(window.plan.length_m, window.source_end_m - window.source_start_m)
                self.assertTrue(all(0. < station <= window.plan.length_m for station, _, _ in window.plan.signals))
                self.assertEqual(len(window.plan.points) - 1, len(window.plan.segment_widths))
                self.assertTrue(np.all(np.linalg.norm(np.diff(window.plan.points, axis=0), axis=1) > 0.))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
