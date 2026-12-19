"""Exercise the packaged command line without a game engine or SSH access."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class LaunchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        here = Path(__file__).resolve().parent
        for module in ("run.py", "report.py"):
            shutil.copy(here / module, self.root)
        (self.root / "control").mkdir()
        shutil.copy(here.parents[2] / "native/belief-search/configs/control.json",
                    self.root / "control")

    def invoke(self, *args):
        return subprocess.run([sys.executable, "-B", "run.py", "output", *args],
                              cwd=self.root, text=True, capture_output=True)

    def test_full_run_requires_explicit_unique_worker_counts(self):
        for args in ((), ("--workers", "48", "48"), ("--workers", "48", "--smoke")):
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args).returncode, 2)
                self.assertFalse((self.root / "output").exists())

    def test_plan_writes_two_single_pass_configs(self):
        result = self.invoke("--plan")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.root / "output"
        self.assertEqual({p.name for p in output.iterdir()}, {"48.json", "96.json"})
        configs = []
        for count in (48, 96):
            config = json.loads((output / f"{count}.json").read_bytes())
            self.assertEqual(config.pop("workers"), count)
            self.assertEqual(4 * config["deals"], 2500)
            self.assertEqual(config["control_opponent"], "control")
            configs.append(config)
        self.assertEqual(*configs)
