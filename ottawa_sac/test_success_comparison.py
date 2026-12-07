"""Check the retained evaluation coverage, provenance, and checkpoint counters."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import build_success_comparison as report


class EvaluationValidationTests(unittest.TestCase):
    def setUp(self):
        self.expected, rows = {}, []
        for scenario in report.SCENARIOS:
            group = scenario.split("_")[0]
            for number in range(50):
                route_id = f"test_{group}_{number + 1:02d}"
                self.expected[scenario, route_id] = dict(seed=61000 + number, length_m=500 + number)
                success = number % 4 != 0
                rows.append(dict(scenario=scenario, route_id=route_id, driver="sac", seed=61000 + number,
                                 path_length_m=500 + number, steps=10, simulated_time_s=2.0,
                                 terminated=True, truncated=False, arrived=success, ego_success=success,
                                 failures=[] if success else ["out_of_lane"], npc_issues=[]))
        self.hashes = dict(map_sha256="1" * 64, routes_sha256="2" * 64, model_sha256="7" * 64,
                           config_sha256={f"{name}.json": "3" * 64 for name in ("common", *report.SCENARIOS)})
        self.documents = {}
        for filename, selected in (("one.json", rows[:150]), ("two.json", rows[150:])):
            self.documents[filename] = dict(
                status="complete", rows=selected,
                jobs=[{key: row[key] for key in ("scenario", "route_id", "driver")} for row in selected],
                episodes=len(selected), successes=sum(row["ego_success"] for row in selected),
                adapter_sha256="4" * 64, runner_sha256="5" * 64, test_loader_sha256="6" * 64,
                source_sha256={name: "8" * 64 for name in report.PHYSICS_FILES | {report.POLICY_FILE}},
                model_timesteps=10000, reused_environment=True, **copy.deepcopy(self.hashes))

    def validate(self):
        return report.validate_documents(self.documents, self.expected, self.hashes)

    def test_complete_coverage(self):
        rows, manifest = self.validate()
        self.assertEqual(len(rows), 300)
        self.assertEqual(manifest["model_timesteps"], 10000)

    def test_missing_partition(self):
        del self.documents["two.json"]
        with self.assertRaisesRegex(ValueError, "exactly 300"):
            self.validate()

    def test_duplicate_job(self):
        self.documents["one.json"]["rows"].append(self.documents["one.json"]["rows"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate job"):
            self.validate()

    def test_overlapping_partitions(self):
        self.documents["two.json"] = copy.deepcopy(self.documents["one.json"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.validate()

    def test_declared_order(self):
        self.documents["one.json"]["jobs"].reverse()
        with self.assertRaisesRegex(ValueError, "execution order"):
            self.validate()

    def test_benchmark_order(self):
        self.documents["one.json"]["jobs"].reverse()
        self.documents["one.json"]["rows"].reverse()
        with self.assertRaisesRegex(ValueError, "Benchmark execution order"):
            self.validate()

    def test_wrong_declared_driver(self):
        self.documents["one.json"]["jobs"][0]["driver"] = "teacher"
        with self.assertRaisesRegex(ValueError, "Wrong declared driver"):
            self.validate()

    def test_route_fields(self):
        for key, value in (("seed", 999), ("path_length_m", 1), ("steps", 0), ("simulated_time_s", float("nan"))):
            with self.subTest(field=key):
                documents = copy.deepcopy(self.documents)
                documents["one.json"]["rows"][0][key] = value
                with self.assertRaises(ValueError):
                    report.validate_documents(documents, self.expected, self.hashes)

    def test_complete_counters(self):
        for key, value in (("status", "running"), ("episodes", 149), ("successes", 0)):
            with self.subTest(field=key):
                documents = copy.deepcopy(self.documents)
                documents["one.json"][key] = value
                with self.assertRaises(ValueError):
                    report.validate_documents(documents, self.expected, self.hashes)

    def test_recorded_input_hashes(self):
        for key in self.hashes:
            with self.subTest(field=key):
                documents = copy.deepcopy(self.documents)
                documents["one.json"][key] = {} if key == "config_sha256" else "a" * 64
                with self.assertRaisesRegex(ValueError, f"Recorded {key} differs"):
                    report.validate_documents(documents, self.expected, self.hashes)

    def test_runtime_manifest_consistency(self):
        self.documents["two.json"]["runner_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            self.validate()

    def test_missing_policy_source(self):
        del self.documents["one.json"]["source_sha256"][report.POLICY_FILE]
        with self.assertRaisesRegex(ValueError, "source manifest"):
            self.validate()

    def test_failure_flags(self):
        for changes in (dict(truncated=True), dict(ego_success=True), dict(terminated=False),
                        dict(failures=["out_of_lane", "out_of_lane"])):
            with self.subTest(changes=changes):
                documents = copy.deepcopy(self.documents)
                documents["one.json"]["rows"][0].update(changes)
                with self.assertRaises(ValueError):
                    report.validate_documents(documents, self.expected, self.hashes)

    def test_selected_checkpoint_counter(self):
        self.documents["one.json"]["model_timesteps"] = 44000
        with self.assertRaisesRegex(ValueError, "10000-step"):
            self.validate()


class ModelAndArtifactTests(unittest.TestCase):
    def test_checkpoint_metadata_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ottawa_sac"
            root.mkdir()
            path = root.parent / report.MODEL_FILE
            path.parent.mkdir()
            data = dict(num_timesteps=10000, _n_updates=2435, body_control_parent_timesteps=44000,
                        body_control_parent_updates=11000)
            with ZipFile(path, "w") as archive:
                archive.writestr("data", json.dumps(data))
            manifest = dict(model_sha256=report.digest(path), model_timesteps=10000)
            model = report.model_record(root, manifest)
            self.assertEqual(model["residual_timesteps"], 10000)
            self.assertEqual(model["residual_sac_updates"], 2435)
            self.assertEqual(model["parent_timesteps"], 44000)
            manifest["model_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "hash differs"):
                report.model_record(root, manifest)
            data["num_timesteps"] = 20000
            with ZipFile(path, "w") as archive:
                archive.writestr("data", json.dumps(data))
            manifest["model_sha256"] = report.digest(path)
            with self.assertRaisesRegex(ValueError, "timestep counter differs"):
                report.model_record(root, manifest)

    def test_retained_real_evaluations(self):
        result = report.build_report()
        self.assertEqual(result["overall"]["episodes"], 300)
        self.assertEqual(result["overall"]["successes"], 242)
        self.assertEqual(result["long_pooled"]["episodes"], 100)
        self.assertEqual(result["long_pooled"]["successes"], 74)
        self.assertEqual([result["scenarios"][name]["successes"] for name in report.SCENARIOS],
                         [41, 41, 43, 43, 37, 37])
        self.assertEqual(result["overall"]["failure_counts"], {"out_of_lane": 58})
        self.assertEqual(result["model"]["sha256"],
                         "aca031dfcaaa3d3bc3c98e587397731b9c235029bbd19812e5b7092298d9681b")
        provenance = result["provenance"]
        self.assertEqual(provenance["recorded_evaluation_commit"], report.SOURCE_COMMIT)
        self.assertIn("reference_runtime/success_evaluation/evaluate_sac_ottawa.py",
                      provenance["recorded_source_urls"]["runner"])
        self.assertEqual(set(provenance["inputs_sha256"]), set(report.EVALUATION_FILES))
        self.assertIn(report.POLICY_FILE, provenance["current_source_sha256"])
        self.assertEqual(len(result["routes"]), 300)


if __name__ == "__main__":
    unittest.main()
