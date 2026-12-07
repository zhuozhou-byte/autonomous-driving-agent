"""Exercise comparison validation with synthetic completed evaluations only."""

import copy
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import build_success_comparison as builder


class EvaluationValidationTests(unittest.TestCase):
    def setUp(self):
        self.expected, rows = {}, []
        for scenario in builder.SCENARIOS:
            group = scenario.split("_")[0]
            for number in range(1, 51):
                route_id = f"test_{group}_{number:02d}"
                seed, length = 61000 + number, 500. + number
                self.expected[scenario, route_id] = dict(seed=seed, length_m=length)
                success = number % 4 != 0
                rows.append(dict(scenario=scenario, route_id=route_id, driver="sac", seed=seed,
                                 path_length_m=length, steps=10, simulated_time_s=2., terminated=True,
                                 truncated=False, arrived=success, ego_success=success,
                                 failures=[] if success else ["out_of_lane"], npc_issues=[], first_issue=None))
        self.hashes = dict(map_sha256="1" * 64, routes_sha256="2" * 64,
                           config_sha256={f"{name}.json": "3" * 64 for name in ("common", *builder.SCENARIOS)})
        self.documents = {}
        for name, selected in (("one.json", rows[:150]), ("two.json", rows[150:])):
            self.documents[name] = dict(status="complete", rows=selected,
                                        jobs=[{key: row[key] for key in ("scenario", "route_id", "driver")} for row in selected],
                                        episodes=len(selected), successes=sum(row["ego_success"] for row in selected),
                                        adapter_sha256="4" * 64, runner_sha256="5" * 64,
                                        test_loader_sha256="6" * 64, model_sha256="7" * 64,
                                        source_sha256={name: "8" * 64 for name in (*builder.CORE_FILES, "merge_geometry.py")},
                                        model_timesteps=44000, reused_environment=True, **copy.deepcopy(self.hashes))

    def validate(self, captured=True):
        return builder.validate_documents(self.documents, self.expected, self.hashes, captured_configs=captured)

    def test_complete_300_jobs(self):
        rows, manifest = self.validate()
        self.assertEqual(len(rows), 300)
        self.assertEqual(manifest["model_timesteps"], 44000)

    def test_residual_policy_source_is_allowed(self):
        for document in self.documents.values():
            document["source_sha256"]["train_sac_body_control.py"] = "9" * 64
        self.assertEqual(len(self.validate()[1]["source_sha256"]), 7)

    def test_missing_coverage(self):
        del self.documents["two.json"]
        with self.assertRaisesRegex(ValueError, "exactly 300"):
            self.validate()

    def test_duplicate_row(self):
        document = self.documents["one.json"]
        document["rows"].append(copy.deepcopy(document["rows"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate job"):
            self.validate()

    def test_partitions_overlap(self):
        self.documents["two.json"] = copy.deepcopy(self.documents["one.json"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.validate()

    def test_declared_order_differs(self):
        self.documents["one.json"]["jobs"].reverse()
        with self.assertRaisesRegex(ValueError, "execution order"):
            self.validate()

    def test_unexpected_route(self):
        for field in ("rows", "jobs"):
            self.documents["one.json"][field][0]["route_id"] = "test_short_99"
        with self.assertRaisesRegex(ValueError, "Unexpected benchmark"):
            self.validate()

    def test_seed_and_length_mismatch(self):
        original = copy.deepcopy(self.documents)
        for field, value, message in (("seed", -1, "Seed mismatch"), ("path_length_m", 0., "Route length mismatch")):
            with self.subTest(field=field):
                self.documents = copy.deepcopy(original)
                self.documents["one.json"]["rows"][0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.validate()

    def test_incomplete_run_and_counts(self):
        original = copy.deepcopy(self.documents)
        for field, value, message in (("status", "running", "not complete"), ("episodes", 149, "Episode count"),
                                      ("successes", 0, "Success count")):
            with self.subTest(field=field):
                self.documents = copy.deepcopy(original)
                self.documents["one.json"][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.validate()

    def test_partition_manifest_mismatch(self):
        original = copy.deepcopy(self.documents)
        changes = dict(model_sha256="9" * 64, model_timesteps=44001, runner_sha256="a" * 64,
                       adapter_sha256="b" * 64, test_loader_sha256="c" * 64, reused_environment=False)
        for field, value in changes.items():
            with self.subTest(field=field):
                self.documents = copy.deepcopy(original)
                self.documents["two.json"][field] = value
                with self.assertRaisesRegex(ValueError, "Run manifest differs"):
                    self.validate()

    def test_partition_source_hash_mismatch(self):
        self.documents["two.json"]["source_sha256"]["train_sac_route.py"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "Run manifest differs"):
            self.validate()

    def test_missing_core_source(self):
        del self.documents["one.json"]["source_sha256"]["train_sac_route.py"]
        with self.assertRaisesRegex(ValueError, "Missing core"):
            self.validate()

    def test_invalid_hash(self):
        self.documents["one.json"]["model_sha256"] = "invalid"
        with self.assertRaisesRegex(ValueError, "Invalid hash"):
            self.validate()

    def test_map_routes_and_config_mismatch(self):
        original = copy.deepcopy(self.documents)
        for field in ("map_sha256", "routes_sha256", "config_sha256"):
            with self.subTest(field=field):
                self.documents = copy.deepcopy(original)
                self.documents["one.json"][field] = {} if field == "config_sha256" else "a" * 64
                with self.assertRaises(ValueError):
                    self.validate()

    def test_old_reports_may_lack_captured_configs(self):
        for document in self.documents.values():
            del document["config_sha256"]
        self.assertEqual(len(self.validate(captured=False)[0]), 300)
        with self.assertRaisesRegex(ValueError, "Captured config"):
            self.validate(captured=True)

    def test_inconsistent_success_and_timeout(self):
        self.documents["one.json"]["rows"][0]["arrived"] = False
        with self.assertRaisesRegex(ValueError, "Inconsistent success"):
            self.validate()
        row = self.documents["one.json"]["rows"][0]
        row.update(ego_success=False, truncated=True, terminated=False, failures=[])
        with self.assertRaisesRegex(ValueError, "Unmarked timeout"):
            self.validate()

    def test_pairing_uses_route_keys(self):
        baseline, _ = self.validate()
        candidate = copy.deepcopy(baseline)
        gain = next(key for key, row in baseline.items() if not row["ego_success"])
        loss = next(key for key, row in baseline.items() if row["ego_success"])
        candidate[gain].update(ego_success=True, arrived=True, failures=[])
        candidate[loss].update(ego_success=False, arrived=False, failures=["collision"])
        report = builder.summarize(list(reversed(baseline)), baseline, candidate)
        self.assertEqual(report["paired"]["gains"], 1)
        self.assertEqual(report["paired"]["regressions"], 1)
        self.assertEqual(report["paired"]["net_gain"], 0)

    def test_runtime_pair_accepts_only_extra_residual_source(self):
        _, baseline = self.validate()
        candidate = copy.deepcopy(baseline)
        candidate["model_sha256"], candidate["model_timesteps"] = "a" * 64, 20000
        candidate["source_sha256"]["train_sac_body_control.py"] = "9" * 64
        verified = builder.validate_runtime_pair(baseline, candidate)
        self.assertEqual(len(verified["shared_source_sha256"]), 6)
        self.assertEqual(verified["candidate_only_sources"], ["train_sac_body_control.py"])

    def test_runtime_pair_rejects_changed_runtime_or_settings(self):
        _, baseline = self.validate()
        for field in (*builder.EVALUATION_FILES, "config_sha256", "map_sha256", "routes_sha256", "reused_environment"):
            with self.subTest(field=field):
                candidate = copy.deepcopy(baseline)
                candidate[field] = False if field == "reused_environment" else "b" * 64
                with self.assertRaisesRegex(ValueError, "Same-runtime comparison"):
                    builder.validate_runtime_pair(baseline, candidate)
        candidate = copy.deepcopy(baseline)
        candidate["source_sha256"]["merge_geometry.py"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "Shared runtime hashes differ"):
            builder.validate_runtime_pair(baseline, candidate)

    def test_runtime_pair_requires_six_shared_sources(self):
        _, baseline = self.validate()
        candidate = copy.deepcopy(baseline)
        del candidate["source_sha256"]["merge_geometry.py"]
        with self.assertRaisesRegex(ValueError, "Candidate may add only"):
            builder.validate_runtime_pair(baseline, candidate)
        candidate = copy.deepcopy(baseline)
        candidate["source_sha256"]["other_policy.py"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "Candidate may add only"):
            builder.validate_runtime_pair(baseline, candidate)
        del baseline["source_sha256"]["merge_geometry.py"]
        with self.assertRaisesRegex(ValueError, "six shared runtime"):
            builder.validate_runtime_pair(baseline, candidate)

    def test_synthetic_report_separates_traffic_and_model_gains(self):
        root = Path("synthetic")
        original_rows, _ = self.validate()
        row_list = list(original_rows.values())
        template = copy.deepcopy(self.documents["one.json"])
        documents = {}

        def partitions(paths, successes, model_hash, residual=False):
            for index, name in enumerate(paths):
                selected = copy.deepcopy(row_list[index * 300 // len(paths):(index + 1) * 300 // len(paths)])
                for offset, row in enumerate(selected, index * 300 // len(paths)):
                    row.update(ego_success=offset < successes, arrived=offset < successes,
                               failures=[] if offset < successes else ["out_of_lane"])
                document = copy.deepcopy(template)
                document.update(rows=selected, episodes=len(selected),
                                jobs=[{key: row[key] for key in ("scenario", "route_id", "driver")} for row in selected],
                                successes=sum(row["ego_success"] for row in selected), model_sha256=model_hash)
                if residual:
                    document["source_sha256"]["train_sac_body_control.py"] = "a" * 64
                documents[str(root / name)] = document

        candidate_files = ["candidate.json"]
        traffic_files = ["traffic.json"]
        partitions(builder.BASELINE_FILES, 235, "7" * 64)
        partitions(traffic_files, 241, "7" * 64)
        partitions(candidate_files, 245, "9" * 64, residual=True)
        with patch.object(builder, "benchmark", return_value=(self.expected, self.hashes)), \
                patch.object(builder, "read", side_effect=lambda path: copy.deepcopy(documents[str(path)])), \
                patch.object(builder, "digest", return_value="d" * 64), \
                patch.object(builder, "resolve_runtime", return_value={}), \
                patch.object(builder, "model_record", side_effect=lambda _, manifest: dict(sha256=manifest["model_sha256"])), \
                patch.object(builder, "inherited_context", return_value={}), \
                patch.object(builder, "compare_weights", side_effect=lambda _, old, new: dict(weights_unchanged=old == new)):
            report = builder.build_report(root, candidate_files, "Trained SAC", traffic_files)
            legacy = builder.build_report(root, candidate_files, "Trained SAC")
        self.assertEqual(report["overall"]["runtime_baseline"]["successes"], 241)
        self.assertEqual(report["contributions"]["traffic_fixes"]["overall"]["paired"]["net_gain"], 6)
        self.assertEqual(report["contributions"]["trained_model"]["overall"]["paired"]["net_gain"], 4)
        self.assertEqual(set(report["contributions"]["trained_model"]["scenarios"]), set(builder.SCENARIOS))
        self.assertEqual(len(report["routes"]), 300)
        self.assertTrue(all("runtime_baseline" in row for row in report["routes"]))
        self.assertEqual(set(report["provenance"]["models"]), {"baseline", "candidate", "runtime_baseline"})
        self.assertNotIn("contributions", legacy)
        self.assertNotIn("runtime_baseline", legacy["overall"])


class ArtifactValidationTests(unittest.TestCase):
    @staticmethod
    def runner_source(default="old.zip", step="0.2", criteria="('collision', 'out_of_lane')"):
        return ("from pathlib import Path\n"
                f"parser.add_argument('--model', type=Path, default=ROOT / 'models/{default}')\n"
                f"STEP = {step}\nFAILURES = {criteria}\n")

    def runner_fixture(self, root, current, archived):
        manifest = dict(source_sha256={})
        for field, relative in builder.EVALUATION_FILES.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(current if field == "runner_sha256" else "unchanged", encoding="utf-8")
            manifest[field] = builder.digest(path)
        archive = root / builder.EVALUATION_ARCHIVE
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_text(archived, encoding="utf-8")
        manifest["runner_sha256"] = builder.digest(archive)
        return manifest

    def test_archived_runner_accepts_only_model_default_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.runner_fixture(root, self.runner_source(default="new.zip"), self.runner_source())
            resolved = builder.resolve_runtime(root, manifest, baseline=False)["evaluate_sac_ottawa.py"]
            self.assertEqual(resolved["file"], builder.EVALUATION_ARCHIVE.as_posix())
            self.assertEqual(resolved["sha256"], manifest["runner_sha256"])
            self.assertIn("AST identical", resolved["equivalence"])

    def test_archived_runner_rejects_changed_step_or_criteria(self):
        for change in ({"step": "0.4"}, {"criteria": "('collision',)"}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                manifest = self.runner_fixture(root, self.runner_source(default="new.zip", **change), self.runner_source())
                with self.assertRaisesRegex(ValueError, "No verified candidate source: evaluate"):
                    builder.resolve_runtime(root, manifest, baseline=False)

    def test_archived_runner_requires_exact_run_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.runner_fixture(root, self.runner_source(default="new.zip"), self.runner_source())
            manifest["runner_sha256"] = "a" * 64
            with self.assertRaisesRegex(ValueError, "No verified candidate source: evaluate"):
                builder.resolve_runtime(root, manifest, baseline=False)

    def test_archived_runner_does_not_relax_adapter_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.runner_fixture(root, self.runner_source(default="new.zip"), self.runner_source())
            (root / builder.EVALUATION_FILES["adapter_sha256"]).write_text("changed adapter", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No verified candidate source:.*ottawa_env"):
                builder.resolve_runtime(root, manifest, baseline=False)

    def test_runner_equivalence_requires_exactly_one_model_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current, archived = root / "current.py", root / "archived.py"
            archived.write_text(self.runner_source(), encoding="utf-8")
            for text in (self.runner_source() + "parser.add_argument('--model', default='another.zip')\n",
                         self.runner_source().replace("default=ROOT / 'models/old.zip'", "required=True")):
                current.write_text(text, encoding="utf-8")
                self.assertFalse(builder.runner_default_only_match(current, archived))

    def test_baseline_archive_is_independent_of_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = dict(source_sha256={})
            for field, relative in builder.EVALUATION_FILES.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(field.encode())
                manifest[field] = builder.digest(path)
            archive = root / builder.BASELINE_ARCHIVE / "train_sac_route.py"
            archive.parent.mkdir(parents=True)
            archive.write_bytes(b"old runtime")
            manifest["source_sha256"]["train_sac_route.py"] = builder.digest(archive)
            (root / "train_sac_route.py").write_bytes(b"new runtime")
            sources = builder.resolve_runtime(root, manifest, baseline=True)
            self.assertIn("success_baseline", sources["train_sac_route.py"]["file"])
            with self.assertRaisesRegex(ValueError, "No verified candidate"):
                builder.resolve_runtime(root, manifest, baseline=False)

    @staticmethod
    def archive(root, name, payload, steps=44000):
        path = root / "models" / name
        path.parent.mkdir(exist_ok=True)
        with ZipFile(path, "w") as archive:
            archive.writestr("data", json.dumps(dict(num_timesteps=steps, _n_updates=11000)))
            archive.writestr("policy.pth", payload)
        return dict(file=path.relative_to(root).as_posix(), sha256=builder.digest(path))

    def test_repacked_policy_is_not_new_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = self.archive(root, "old.zip", b"identical policy", 44000)
            new = self.archive(root, "new.zip", b"identical policy", 45000)
            self.assertNotEqual(old["sha256"], new["sha256"])
            self.assertTrue(builder.compare_weights(root, old, new)["weights_unchanged"])

    def test_changed_and_reencoded_policy_tensors(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def payload(value, old_format=False):
                buffer = BytesIO()
                torch.save({"actor.weight": torch.tensor([value], dtype=torch.float32)}, buffer,
                           _use_new_zipfile_serialization=not old_format)
                return buffer.getvalue()
            old = self.archive(root, "old.zip", payload(1.))
            same = self.archive(root, "same.zip", payload(1., old_format=True))
            changed = self.archive(root, "changed.zip", payload(2.))
            self.assertTrue(builder.compare_weights(root, old, same)["weights_unchanged"])
            comparison = builder.compare_weights(root, old, changed)
            self.assertFalse(comparison["weights_unchanged"])
            self.assertEqual(comparison["changed_policy_tensors"], ["actor.weight"])

    def test_model_saved_steps_must_match_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.archive(root, "model.zip", b"policy")
            manifest = dict(model_sha256=model["sha256"], model_timesteps=44000)
            self.assertEqual(builder.model_record(root, manifest)["saved_sac_updates"], 11000)
            manifest["model_timesteps"] += 1
            with self.assertRaisesRegex(ValueError, "timestep counter differs"):
                builder.model_record(root, manifest)

    def test_residual_counter_scope_preserves_parent_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "models/residual.zip"
            path.parent.mkdir()
            with ZipFile(path, "w") as archive:
                archive.writestr("data", json.dumps(dict(
                    num_timesteps=20000, _n_updates=4936,
                    body_control_parent_timesteps=44000, body_control_parent_updates=11000,
                    body_control_training={"residual_steps_total": 20000})))
            record = builder.model_record(root, dict(model_sha256=builder.digest(path), model_timesteps=20000))
            self.assertEqual(record["saved_timesteps"], 20000)
            self.assertEqual(record["parent_timesteps"], 44000)
            self.assertEqual(record["parent_sac_updates"], 11000)
            self.assertEqual(record["training"]["residual_steps_total"], 20000)


if __name__ == "__main__":
    unittest.main()
