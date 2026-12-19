"""Summarize completed paired measurements without running any games."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
results = {}
records = paired_games = timed_games = 0
for label, directory in (('one_cpu', 'single-cpu-v3'), ('parallel_48_workers', 'parallel-v3')):
    manifest = json.loads((root / directory / 'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    aggregate = manifest['aggregate']
    ratios = []
    for pair in range(3):
        phases = {p['enabled']: p for p in manifest['phases'] if p['phase'].startswith(f'pair-{pair}-')}
        ratios.append(phases[True]['games_per_second'] / phases[False]['games_per_second'])
    counts = {str(enabled): sum(p['learner_inference_requests'] + p['opponent_inference_requests']
                               for p in manifest['phases'] if p['enabled'] == enabled)
              for enabled in (False, True)}
    assert counts['False'] == counts['True']
    paired = sum(p['games'] for p in manifest['comparisons'])
    exact = sum(p['identical_feature_action_records'] for p in manifest['comparisons'])
    records += exact; paired_games += paired
    timed_games += sum(p['games'] for p in manifest['phases'])
    results[label] = dict(baseline_games_per_second=aggregate['off']['games_per_second'],
        forced_games_per_second=aggregate['on']['games_per_second'],
        throughput_change_percent=100 * (aggregate['speedup'] - 1), paired_speed_ratios=ratios,
        games_per_arm=aggregate['on']['games'], unique_seeded_games=20,
        engine_decisions_per_arm=aggregate['on']['decisions'],
        handled_inside_rust=aggregate['on']['forced_choices_skipped'],
        handled_inside_rust_percent=100 * aggregate['on']['forced_choices_skipped'] / aggregate['on']['decisions'],
        neural_calls_per_arm=counts['True'], neural_calls_saved=0,
        verified_paired_games=paired, identical_recorded_policy_inputs_and_actions=exact,
        maximum_log_probability_difference=max(p['max_abs_log_probability_difference'] for p in manifest['comparisons']),
        maximum_value_difference=max(p['max_abs_value_difference'] for p in manifest['comparisons']),
        affinity=manifest['affinity'], workers=manifest['workers'], runners=manifest['runners'],
        full_manifest=f'{directory}/manifest.json')
timeout = json.loads((root / 'timeout-control/comparison.json').read_text())
summary = dict(conclusion='No throughput improvement; retain as opt-in experiment, disabled by default.',
    machine='raytracer, Intel Core i7-13700K', compiler='rustc 1.98.0',
    runtime_revision=manifest['runtime_revision'], runtime_extension='forced_action and turn_number queries; checked Game.apply remains unchanged',
    native_library_sha256=manifest['library_sha256'], checkpoint=manifest['checkpoint'],
    checkpoint_sha256=manifest['checkpoint_sha256'], results=results,
    measured_workflow='Native game setup, private observations, identity feature encoding, trained neural policy inference, interprocess communication, normal rule application, game isolation/guards, and PPO trajectory writing. No policy training or GPU.',
    protocol='One binary toggled off/on, same policy and game seeds. Three alternating-order pairs per configuration. The original 20-game panel covers all ten Hartford decks. Parallel arms repeat it ten times with distinct game IDs; single-CPU arms use it once. Warmup and model loading are excluded.',
    timed_games=timed_games, verified_paired_games=paired_games,
    identical_recorded_policy_input_action_records=records,
    correctness='All measured games reached natural outcomes; all paired outcomes, life totals, engine action counts, inference counts and recorded learner features/actions matched. Parallel neural outputs allow floating-point tolerance; maximum differences are reported.',
    excluded_slow_case=dict(timeout, explanation='The attempted broader seed panel exceeded the 120-second game watchdog in a Jeskai Artifacts mirror with both modes. The saved 135-record treatment prefix matched the control prefix. The control reached 143 records before its own timeout. Neither is counted as a completed benchmark game; full parity beyond the shared prefix is unverified.'),
    tests=dict(native_rust=5, python_forced_choices_and_playback=15, python_artifact_admission=11,
        catalogue_linkage_check='passed',
        upstream_full_validator='Attempted; requires Git metadata absent from the exported engine snapshot and exited before its suite. Targeted native and Python tests were run separately.'),
    integration=dict(default_enabled=False, enable_environment='PATCHWORK_SKIP_FORCED_CHOICES=1',
        enable_keyword='skip_forced_choices=True', requires_rebuilt_bridge=True,
        conservatively_external=['parametric numeric prompts', 'custom scripted policies'],
        history='Intermediate private observations retained for recurrent histories; compact policies omit unused histories.',
        scope='Only automatic choices; no rules, legality checks, model decisions, or policy records were removed.',
        frozen_benchmark_project='/home/altf4/benchmarks/rustmage-forced-choices-20261109/project',
        final_default='The local playback default was set to off after timing; final Python tests used that default in postrun-project. Timed arms explicitly passed on/off and therefore do not depend on the default.'))
(root / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
print(json.dumps(dict(results=results, timed_games=timed_games,
    identical_recorded_policy_input_action_records=records), indent=2))
