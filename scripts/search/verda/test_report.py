"""Small native-shaped fixtures for the offline Verda panel report."""

from copy import deepcopy
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import report
else:
    import report


class ReportTest(unittest.TestCase):
    def mirror_protocol(self, *, rl=False):
        release = "fixture-rl" if rl else "fixture-imitation"
        files = {"weights.f32": ("1" if rl else "2") * 64}
        if rl:
            files["leaf-identity.f32"] = "3" * 64
        profile = dict(
            settings=dict(mode="search", search=dict(width=6, depth=8, worlds=6)),
            player=dict(files=files),
            values=dict(files={"weights.f32": "4" * 64}),
        )
        # Only these tests recognize the synthetic releases. Pin the profile
        # before making independent copies for the candidate and opponent.
        encoded = json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()
        evaluation = hashlib.sha256(release.encode()).hexdigest()
        report.RELEASES[release] = (evaluation, hashlib.sha256(encoded).hexdigest())
        return dict(
            binary="5" * 64, source={"src/main.rs": "6" * 64},
            rules="91a7111f4d2557fb9a7f92c8d194b979c158ba67", catalog=report.CATALOG, schema=227,
            selection="search", opponent_selection="search", baseline_selection="sampled",
            temperature=0.5, player=profile["player"], values=profile["values"],
            opponent=dict(deepcopy(profile), release=release, evaluation_protocol_sha256=evaluation),
            config=dict(
                player=profile["settings"], control_opponent="control", opponent=None,
                schedule_seed=report.SEED, deals=1, seconds=480, workers=4,
                reference_encoder=False, audit_graphs=False,
            ),
        )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.enterContext(patch.object(report, "RELEASES", {}))
        self.protocol = self.mirror_protocol()
        self.schedule = [
            dict(index=i, block_id=0, decks=["A", "B"], deck_variants=["a", "b"],
                 seed=9, learner_seat=i % 2, starting_player=f"P{i // 2}")
            for i in range(4)
        ]
        self.games = [
            dict(index=i, outcome="win", reason=None, us=(i + 1) * 1000000, peak_kib=1024,
                 opponent_changes=1, player=dict(attempts=[dict(changed=True)], changed=1),
                 transcript=i, future_draws=i + 3)
            for i in range(4)
        ]
        self.games[-1].update(outcome="unfinished", reason="worker_timeout", us=0,
                              future_draws=None, player=dict(changed=0, attempts=[]))
        del self.games[-1]["opponent_changes"]
        self.result = dict(
            deals=1, elapsed_seconds=480, games_per_hour=30,
            results=dict(games=4, wins=3, losses=0, draws=0, unfinished=1),
            unfinished=dict(worker_timeout=1), peak_kib_max_child=1024,
            search=dict(attempts=3, completed=3, changed=3),
            game_us=dict(n=3, median=2000000, p95=2000000, p99=2000000),
        )

    def panel(self, name="panel", compressed=False):
        path = self.folder / name
        path.mkdir()
        schedule = json.dumps(self.schedule).encode()
        self.protocol["schedule"] = hashlib.sha256(schedule).hexdigest()
        (path / "schedule.json").write_bytes(schedule)
        (path / "protocol.json").write_text(json.dumps(self.protocol))
        (path / "result.json").write_text(json.dumps(self.result))
        rows = "".join(json.dumps(g) + "\n" for g in reversed(self.games)).encode()
        if compressed:
            (path / "games.jsonl.gz").write_bytes(gzip.compress(rows))
        else:
            (path / "games.jsonl").write_bytes(rows)
        return path

    def cli(self, path, *options):
        argv = [report.__file__, "--deals", "1", str(path), *options]
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", io.StringIO()) as output:
            report.main()
            return output.getvalue()

    def test_production_cli_rejects_fixture_release(self):
        result = subprocess.run(
            [sys.executable, "-B", report.__file__, "--deals", "1", str(self.panel())],
            cwd=self.folder, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown opponent release", result.stderr)

    def test_cli_parses_worker_failures_and_optional_telemetry(self):
        path = self.panel(compressed=True)
        telemetry = dict(workers=4, cpu_percent=150.1, peak_pss_kib=7124)
        (path / "telemetry.json").write_text(json.dumps(telemetry))
        (s,) = json.loads(self.cli(path, "--json"))
        self.assertEqual(s["timeouts"], 1)
        self.assertEqual(s["natural_per_minute"], 0.375)
        self.assertEqual(s["scheduled_per_minute"], 0.5)
        self.assertNotIn("projected_minutes_10k_scheduled", s)
        self.assertEqual(s["timed_games"], 3)
        self.assertEqual(s["game_seconds"]["p95"], 2)
        self.assertEqual(s["telemetry"], telemetry)
        text = self.cli(path)
        self.assertIn("peak process tree PSS", text)
        self.assertNotIn("10k", text)

    def test_comparison_reports_variation_without_rejecting_different_hardware(self):
        a = self.panel("a")
        self.games[2]["transcript"] += 1
        self.protocol["config"]["workers"] = 8
        self.protocol["binary"] = "0" * 64
        _, b = report.compare([a, self.panel("b")], 1)
        self.assertFalse(b["same_binary"])
        self.assertEqual(b["differences_from_first"]["transcript"], 1)
        self.assertEqual(b["differences_from_first"]["outcome_or_reason"], 0)

    def test_schedule_pin_structure_and_cross_panel_equality(self):
        a = self.panel("a")
        with self.assertRaisesRegex(ValueError, "unexpected benchmark schedule"):
            report.verify_schedule((a / "schedule.json").read_bytes(),
                                   self.protocol["schedule"], report.DEALS)
        for row in self.schedule:
            row["seed"] += 1
        with self.assertRaisesRegex(ValueError, "different schedule"):
            report.compare([a, self.panel("b")], 1)
        self.schedule[2]["learner_seat"] = 1
        with self.assertRaisesRegex(ValueError, "broken four-game block"):
            report.compare([self.panel("c")], 1)

    def test_pinned_profiles(self):
        original = self.protocol["opponent"]["release"]
        self.protocol["opponent"]["release"] = "other"
        with self.assertRaisesRegex(ValueError, "opponent release"):
            report.compare([self.panel("a")], 1)
        self.protocol["opponent"]["release"] = original
        self.protocol["player"]["files"]["weights.f32"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "model hashes"):
            report.compare([self.panel("b")], 1)

    def test_opponent_must_match_the_pinned_candidate(self):
        self.protocol["opponent"]["settings"]["search"]["depth"] += 1
        self.assertEqual(self.protocol["config"]["player"]["search"]["depth"], 8)
        with self.assertRaisesRegex(ValueError, "opponent release, settings or model hashes"):
            report.compare([self.panel()], 1)

    def test_rl_mirror_rejects_different_releases_and_missing_leaf_identity(self):
        old = self.panel("imitation")
        self.protocol = self.mirror_protocol(rl=True)
        new = self.panel("rl")
        self.assertEqual(report.compare([new], 1)[0]["release"], self.protocol["opponent"]["release"])
        with self.assertRaisesRegex(ValueError, "different Control release"):
            report.compare([old, new], 1)
        del self.protocol["player"]["files"]["leaf-identity.f32"]
        with self.assertRaisesRegex(ValueError, "model hashes"):
            report.compare([self.panel("missing")], 1)

    def test_requires_overrides_on_full_panels(self):
        for game in self.games[:-1]:
            game["opponent_changes"] = 0
        folder = self.panel()
        self.assertEqual(report.compare([folder], 1)[0]["opponent_overrides"], 0)
        with patch.object(report, "DEALS", 1):
            with self.assertRaisesRegex(ValueError, "missing real search overrides"):
                report.read_games(folder / "games.jsonl", 1, self.result)

    def test_full_panel_projection_checks_measured_durations(self):
        path = self.panel() / "games.jsonl"
        with patch.object(report, "DEALS", 1):
            stats, _ = report.read_games(path, 1, self.result)
            self.assertEqual(stats["projected_minutes_10k_scheduled"], 20000)
            self.result["game_us"]["p99"] += 1
            with self.assertRaisesRegex(ValueError, "mismatched p99"):
                report.read_games(path, 1, self.result)

    def test_duplicate_game_and_inconsistent_result(self):
        self.result["search"]["changed"] = 1
        with self.assertRaisesRegex(ValueError, "mismatched search totals"):
            report.compare([self.panel("a")], 1)
        self.games[1]["index"] = 0
        with self.assertRaisesRegex(ValueError, "duplicate or invalid index"):
            report.compare([self.panel("b")], 1)


if __name__ == "__main__":
    unittest.main()
