import csv
import importlib.util
import json
import pickle
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import lmdb
import numpy as np

from txfpdinov3.constants import SIG53_CLASSES
from txfpdinov3.data.sig53_source import PROVENANCE_FILE, read_inventory, read_sample, read_selection, validate_provenance


ROOT = Path(__file__).resolve().parents[1]


class Sig53SourceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.source = self.work / "sig53"
        self.source.mkdir()
        self.descriptor = self.source / "sig53.json"
        self.descriptor.write_text(json.dumps({
            "release": "fixture", "variant": "clean", "train_lmdb": "clean_train", "normalized_iq": True,
        }), encoding="utf-8")
        environment = lmdb.open(str(self.source / "clean_train"), map_size=2**22, max_dbs=2)
        try:
            data = environment.open_db(b"data")
            labels = environment.open_db(b"label")
            qpsk = SIG53_CLASSES.index("qpsk")
            rng = np.random.default_rng(19)
            vectors = rng.choice(np.array([1+1j, 1-1j, -1+1j, -1-1j], dtype=np.complex64), size=(25, 2048))
            vectors[1] = vectors[0]
            with environment.begin(write=True) as transaction:
                for index, iq in enumerate(vectors):
                    key = pickle.dumps(index)
                    transaction.put(key, pickle.dumps(iq), db=data)
                    transaction.put(key, pickle.dumps((qpsk if index < 24 else 0, 30.0)), db=labels)
        finally:
            environment.close()

    def test_selection_is_deterministic_and_filters_duplicates(self):
        first, source = read_selection(self.source, 23, 2048, 42)
        second, replay = read_selection(self.source, 23, 2048, 42)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(source, replay)
        self.assertEqual(len({entry["source_iq_sha256"] for entry in source["samples"]}), 23)
        self.assertNotIn(24, [entry["sig53_index"] for entry in source["samples"]])
        with self.assertRaisesRegex(ValueError, "found 23"):
            read_selection(self.source, 24, 2048, 42)

    def test_pipeline_dry_run_binds_source_without_writing_outputs(self):
        run_root = self.work / "run"
        command = [
            sys.executable, str(ROOT / "skills/rf-fingerprint-pipeline/scripts/run.py"),
            "--sig53-root", str(self.source), "--run-root", str(run_root), "--dry-run",
        ]
        plan = json.loads(subprocess.check_output(command, cwd=ROOT, encoding="utf-8"))
        digest = plan["source"]["selection_sha256"]
        self.assertIn(digest, plan["dag"][0]["command"])
        self.assertNotIn("--fresh", plan["dag"][0]["command"])
        self.assertIn(digest, plan["dag"][1]["command"])
        self.assertFalse(run_root.exists())

    def test_inventory_and_non_qpsk_selection_use_original_labels(self):
        inventory = read_inventory(self.source)
        other = SIG53_CLASSES[0]
        self.assertEqual(inventory["samples"], 25)
        self.assertEqual(inventory["class_counts"], {other: 1, "qpsk": 24})
        info, iq = read_sample(self.source, 24)
        self.assertEqual((info["modulation"], info["iq_length"]), (other, 2048))
        result, source = read_selection(self.source, 1, 2048, 42, other, indices=[24])
        np.testing.assert_array_equal(result[0], iq)
        self.assertEqual(source["requested_indices"], [24])
        with self.assertRaisesRegex(ValueError, "expected qpsk"):
            read_selection(self.source, 1, 2048, 42, "qpsk", indices=[24])

        run_root = self.work / "other"
        command = [
            sys.executable, str(ROOT / "skills/rf-fingerprint-pipeline/scripts/run.py"), "--dry-run",
            "--sig53-root", str(self.source), "--run-root", str(run_root), "--scenes", "1",
            "--modulation", other, "--sig53-indices", "24",
        ]
        plan = json.loads(subprocess.check_output(command, cwd=ROOT, encoding="utf-8"))
        self.assertEqual(plan["source"]["modulation"], other)
        self.assertEqual(plan["source"]["requested_indices"], [24])
        self.assertIn("--sig53-indices", plan["dag"][0]["command"])
        self.assertFalse(run_root.exists())

    def test_synthesis_adapter_and_provenance_without_scientific_processing(self):
        scope = runpy.run_path(str(ROOT / "skills/rf-signal-synthesis/scripts/run.py"))
        run_root = self.work / "run"
        pool = run_root / "source_pool.h5"
        dataset = run_root / "dataset.h5"
        args = SimpleNamespace(
            pool=str(pool), dataset=str(dataset), sig53_root=str(self.source),
            sig53_selection="obsolete", scenes=3, length=2048, pool_seed=42, force=False,
        )

        def dataset_fixture(_args):
            with h5py.File(dataset, "w") as handle:
                handle.create_dataset("iq", shape=(3, 2048), dtype=np.complex64)
                handle["scene_id"] = [0, 1, 2]
                handle["base_id"] = [2, 0, 1]
                handle["split"] = [0, 1, 2]
                handle["condition"] = [b"awgn"] * 3
                handle["variant"] = [b"all_on"] * 3
                handle["fp_mask"] = [b"111111"] * 3
                handle.attrs.update(profile_id="fixture", profile_sha256="a" * 64, modulation="qpsk")
                handle.attrs["source_pool_sha256"] = scope["pool_digest"](pool)
            dataset.with_suffix(".json").write_text('{"counts":{"captures":3}}', encoding="utf-8")

        build = scope["build_from_sig53"]
        with patch.dict(build.__globals__, {"build_dataset": dataset_fixture}):
            with self.assertRaisesRegex(SystemExit, "changed after preflight"):
                build(args)
            self.assertFalse(run_root.exists())
            _, selected = read_selection(self.source, 3, 2048, 42)
            args.sig53_selection = selected["selection_sha256"]
            build(args)

        provenance = run_root / PROVENANCE_FILE
        validate_provenance(dataset, pool, provenance, args.sig53_selection)
        with provenance.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["experiment_split"] for row in rows], ["train", "val", "test"])
        self.assertEqual(int(rows[0]["sig53_index"]), selected["samples"][2]["sig53_index"])
        with provenance.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["extra"])
        with self.assertRaisesRegex(ValueError, "extra rows"):
            validate_provenance(dataset, pool, provenance, args.sig53_selection)

    @unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"), "Web Agent extras")
    def test_web_panel_launches_only_ready_default_smoke(self):
        from fastapi.testclient import TestClient

        from apps.agent_console.backend import planning
        from apps.agent_console.backend.app import create_app
        from apps.agent_console.backend.settings import Settings

        settings = Settings(
            project_root=ROOT, output_root=self.work / "agent_runs",
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
        )
        client = TestClient(create_app(settings=settings))
        native_dry_run = planning._pipeline_dry_run

        for label, source, epochs, expected in (
            ("missing", self.work / "missing", 1, "planned"),
            ("custom", self.source, 2, "planned"),
            ("default", self.source, 1, "running"),
        ):
            with self.subTest(mode=label):
                def plan_fixture(project_root, run_root, preset, *, options):
                    argv = list(options)
                    argv[argv.index("--sig53-root") + 1] = str(source)
                    result = native_dry_run(project_root, run_root, preset, options=argv)
                    # The authorization test exercises the source gate without requiring local model weights.
                    result["blockers"] = [item for item in result["blockers"] if str(source) in item]
                    return result

                with patch.object(planning, "_pipeline_dry_run", side_effect=plan_fixture), patch(
                    "apps.agent_console.backend.app.threading"
                ) as threading_module:
                    response = client.post("/api/skills/pipeline/plan", json={
                        "thread_id": f"sig53_{label}", "auto_execute": True,
                        "params": {
                            "signal_synthesis": {"pool_mode": "sig53"}, "fingerprint_detect": {"epochs": epochs},
                        },
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    run = next(iter(response.json()["runs"].values()))
                    self.assertEqual(run["status"], expected)
                    self.assertEqual(run["plan"]["executable"], label != "missing")
                    self.assertEqual(threading_module.Thread.call_count, int(expected == "running"))
                    self.assertFalse((Path(run["run_dir"]) / "dataset.h5").exists())

    @unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"), "Web Agent extras")
    def test_chat_all_53_plans_each_mounted_class_without_dispatching(self):
        from fastapi.testclient import TestClient

        from apps.agent_console.backend import planning
        from apps.agent_console.backend.app import create_app
        from apps.agent_console.backend.settings import Settings

        inventory = read_inventory(self.source)
        settings = Settings(
            project_root=ROOT, output_root=self.work / "batch_runs",
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
        )
        native_dry_run = planning._pipeline_dry_run

        def dry_run_fixture(project_root, run_root, preset, *, options):
            argv = list(options)
            argv[argv.index("--sig53-root") + 1] = str(self.source)
            return native_dry_run(project_root, run_root, preset, options=argv)

        with TestClient(create_app(settings=settings)) as client, patch(
            "apps.agent_console.backend.app.sig53_inventory", return_value=inventory,
        ), patch.object(planning, "_pipeline_dry_run", side_effect=dry_run_fixture), patch(
            "apps.agent_console.backend.app.interpret_dialogue",
        ) as model, patch("apps.agent_console.backend.app.threading") as execution_threads:
            response = client.post("/api/chat", json={
                "thread_id": "sig53_batch", "message": "用全部 53 种调制，每种 1 条，只生成计划",
            })
            self.assertEqual(response.status_code, 200, response.text)
            runs = list(response.json()["runs"].values())
            self.assertEqual(len(runs), len(inventory["class_counts"]))
            self.assertEqual(len({run["run_dir"] for run in runs}), len(runs))
            self.assertEqual({run["plan"]["config"]["modulation"] for run in runs}, set(inventory["class_counts"]))
            for run in runs:
                plan = run["plan"]
                self.assertEqual(run["status"], "planned")
                self.assertTrue(plan["sig53_batch"] and plan["requires_approval"])
                self.assertEqual(plan["config"]["source"]["modulation"], plan["config"]["modulation"])
                self.assertEqual(plan["config"]["source"]["source_count"], 1)
                self.assertIn("--sig53-root", plan["steps"][0]["command"])
                self.assertNotIn("--fresh", plan["steps"][0]["command"])
                self.assertFalse((Path(run["run_dir"]) / "dataset.h5").exists())
            self.assertIn("未启动实验", response.json()["messages"][-1]["content"])

            query = client.post("/api/chat", json={
                "thread_id": "sig53_question", "message": "Sig53 支持全部 53 种调制吗？",
            })
            self.assertEqual(query.status_code, 200, query.text)
            self.assertFalse(query.json()["runs"])
            model.assert_not_called()
            execution_threads.Thread.assert_not_called()


if __name__ == "__main__":
    unittest.main()
