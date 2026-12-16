#!/usr/bin/env bash
# Rerun the six comparisons and controls on Raytracer. Requires the frozen inputs.
set -eo pipefail
reports="$(cd "$(dirname "$0")" && pwd)"
export B="${B:-$HOME/benchmarks/belief-20261216}"
export D="${D:-$HOME/benchmarks/belief-decks-20261216}"
env_file="${BELIEF_ENV:-$HOME/benchmarks/mtgo-cpu-gpu-20261024/env.sh}"
source "$env_file"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3
export TF_FORCE_GPU_ALLOW_GROWTH=true
for path in "$B/pack/packed.json" "$B/analysis/catalog.npz" "$B/models/run1/history/best.npz" \
            "$D/features/features.json" "$B"/analysis/{validation,test,wide}/summary.json
do
    test -r "$path" || { echo "Missing frozen input $path" >&2; exit 1; }
done
(
    cd "$reports"
    sha256sum -c study-source.tar.gz.sha256
)
W="$(mktemp -d "${BELIEF_PARENT:-$HOME/benchmarks}/belief-six-rerun-XXXXXXXX")"
export W
printf 'New results directory %s\n' "$W"
cd "$W"
mkdir logs
tar xzf "$reports/study-source.tar.gz"
S="$W/study-source"
(
    cd "$S"
    sha256sum -c SHA256SUMS > "$W/logs/archive-checksums.log"
    sha256sum -c "$reports/logs/pretest.sha256"
)
run_stage() {
    local snapshot="$1" log="$2" stage="$3"
    shift 3
    PYTHONPATH="$S/$snapshot/src" nice -n 8 python -u -m "patchwork_automaton.belief.studies.$stage" "$@" 2>&1 | tee "logs/$log.log"
}

# Rebuild the two training folds by match. Validation and test use the frozen panels.
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$S/portable_v2/src" nice -n 12 python -m unittest discover \
    -s "$S/portable_v2/tests" -p 'test_belief*.py' 2>&1 | tee logs/portable_v2-tests.log
run_stage fit_v1 panel proposals --pack "$B/pack" --features "$D/features" \
    --catalog "$B/analysis/catalog.npz" --out panel --limit 24
for arm in control hard tactical
do
    run_stage fit_v1 "fit-$arm" train_hand --arm "$arm" --out fit --seed 42
done
for arm in attention slots
do
    run_stage fit_v2 "fit-$arm" train_hand --arm "$arm" --out fit --seed 42
done
run_stage rank_v2 fit-rank-verified rank --out fit/rank-verified --batch 512 --epochs 5 --seed 42
run_stage opponent_v1 fit-opponent opponent --out fit/opponent --batch 2048 --epochs 7 --seed 42
PYTHONPATH="$S/joint_v1/src" nice -n 6 python -u -m patchwork_automaton.belief.studies.train_joint \
    --out fit/joint --batch 192 --epochs 10 --seed 42 >logs/fit-joint.log 2>&1

# Select the positive filter strength from validation. Reuse the verified history draws.
run_stage eval_v2 verified-val benchmark --split 1 --rank fit/rank-verified --out verified-val --groups primary one
run_stage filter_v1 val-filter filter_eval --split 1 --forecasts verified-val --out val-filter
run_stage flat_v1 val-flat flat_filter --split 1 --forecasts verified-val --out val-flat
run_stage forward_v1 forward-val forward_eval --split 1 --forecasts verified-val --out forward-val
run_stage probe_v1 joint-val benchmark --split 1 --rank fit/rank-verified --joint fit/joint --out joint-val --groups primary one
run_stage weight_v1 weight-val weight_check --out weight-val

# Main and secondary evaluations.
run_stage eval_v2 test benchmark --split 2 --rank fit/rank-verified --out test --groups primary one
run_stage eval_v2 test-full benchmark --split 2 --rank fit/rank-verified --out test --groups full
run_stage eval_v2 test-filter filter_eval --split 2 --forecasts test --out test-filter --selection val-filter/selection.json
run_stage eval_v2 test-flat flat_filter --split 2 --forecasts test --out test-flat --selection val-flat/receipt.json
run_stage forward_v1 forward-test forward_eval --split 2 --forecasts test --out forward-test --selection forward-val/receipt.json
run_stage eval_v2 test-known known --split 2 --out test-known
run_stage probe_v1 joint-test benchmark --split 2 --rank fit/rank-verified --joint fit/joint --out joint-test --groups primary one full
CUDA_VISIBLE_DEVICES=-1 run_stage reports_v1 role-reference role_reference --out role-reference
run_stage probe_v1 probe role_probe --out fit/probe --predictions test-probe --epochs 6
run_stage broad_v1 test-oracle oracle --out test-oracle
run_stage broad_v1 wide benchmark --split 2 --wide --rank fit/rank-verified --out wide --groups primary full --batch 64
run_stage catalog_v1 all-catalog complete_catalog --out all-catalog
run_stage catalog_v1 repeat benchmark --split 2 --rank fit/rank-verified --draw-seed 22424 --out repeat --groups primary
run_stage catalog_v1 repeat-legacy audit --repeat repeat --out repeat/audit.json
run_stage weight_v1 weight-test weight_check --selection weight-val/selection.json --out weight-test

CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$S/probe_v1/src" nice -n 13 python -u "$reports/coverage_check.py" \
    --out coverage.json 2>&1 | tee logs/coverage.log

# Follow-ups reuse the exact public trajectories and validation selections.
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$S/probe_v1/src" nice -n 13 python -u "$reports/weighted_filter.py" \
    --out weighted 2>&1 | tee logs/weighted.log
PYTHONPATH="$S/probe_v1/src" nice -n 12 python -u "$reports/ranked_particles.py" \
    --out ranked-particles 2>&1 | tee logs/ranked-particles.log
PYTHONPATH="$S/probe_v1/src" nice -n 13 python -u "$reports/joint_check.py" \
    --out joint-pairs 2>&1 | tee logs/joint-pairs.log

CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$S/probe_v1/src" nice -n 12 python -u "$reports/deck_sensitivity.py" \
    --extra joint-test/primary --out list-sensitivity-joint 2>&1 | tee logs/list-sensitivity-joint.log

# Aggregate without copying game records or per-frame answers.
export CUDA_VISIBLE_DEVICES=-1
run_stage probe_v1 statistics summaries --out statistics --joint joint-test --forward forward-test \
    --oracle test-oracle --wide wide --complete all-catalog
run_stage probe_v1 tactical-stats tactical_report --probe test-probe --joint joint-test --out tactical-stats
run_stage probe_v1 training-stats training_report --out training-stats
cp tactical-stats/*.csv training-stats/*.csv weight-test/weight-check.csv weighted/weighted.csv ranked-particles/combined.csv \
    list-sensitivity-joint/sensitivity.csv joint-pairs/joint-check.csv statistics/
mkdir portable_v2
python "$S/portable_v2/package.py" --source "$S/portable_v2/src" --base "$B" --trial "$W" \
    --dest portable_v2/ranked-hands.tar.gz
(
    cd portable_v2
    sha256sum -c ranked-hands.tar.gz.sha256
    tar xzf ranked-hands.tar.gz
    cd ranked-hands
    sha256sum -c SHA256SUMS > "$W/logs/portable-v2-checksums.log"
    PYTHONPATH=src python example.py 2>&1 | tee "$W/logs/portable-v2-example.log"
)
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 run_stage portable_v2 portable-v2-timing timing \
    --pack "$B/pack" --bundle "$W/portable_v2/ranked-hands" --positions 128 --out portable_v2/timing.json
mkdir trajectory_v1
python "$reports/build_weighted.py" --rank portable_v2/ranked-hands.tar.gz --study "$W" \
    --source "$reports/trajectory-addon" --dest trajectory_v1/weighted-hands.tar.gz
(
    cd trajectory_v1
    sha256sum -c weighted-hands.tar.gz.sha256
    tar xzf weighted-hands.tar.gz
    cd weighted-hands
    sha256sum -c SHA256SUMS > "$W/logs/weighted-checksums.log"
    PYTHONPATH=src python example_weighted.py 2>&1 | tee "$W/logs/weighted-example.log"
    PYTHONPATH=src python -m unittest discover -s tests -p 'test_belief*.py' 2>&1 | tee "$W/logs/weighted-tests.log"
)
export PYTHONPATH="$W/trajectory_v1/weighted-hands/src"
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 nice -n 12 python -u "$reports/validate_worlds.py" \
    --bundle trajectory_v1/weighted-hands --positions 256 --out trajectory_v1/check.json 2>&1 | tee logs/weighted-compare.log
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 nice -n 12 python -u "$reports/example_joint.py" \
    --bundle trajectory_v1/weighted-hands --joint fit/joint 2>&1 | tee logs/joint-example.log
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 nice -n 12 python -u "$reports/joint_sampler_check.py" \
    --bundle trajectory_v1/weighted-hands --positions 128 --out trajectory_v1/joint.json 2>&1 | tee logs/joint-sampler-check.log
printf 'Finished. Tables are under %s/statistics\n' "$W"
