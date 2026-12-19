set -e
source /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/env.sh
cd /home/altf4/benchmarks/standard-ppo-100000-1k-20261028/optimization/project-compact-v1
export PYTHONPATH=src:tests:. CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=3 KERAS_BACKEND=tensorflow
timeout -k 10s 900s /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python -u /home/altf4/benchmarks/standard-ppo-100000-1k-20261028/optimization/benchmark-deterministic.py --deterministic --output /home/altf4/benchmarks/standard-ppo-100000-1k-20261028/optimization/dense-deterministic > /home/altf4/benchmarks/standard-ppo-100000-1k-20261028/optimization/dense-deterministic.log 2>&1
timeout -k 10s 900s /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python -u /home/altf4/benchmarks/standard-ppo-100000-1k-20261028/optimization/benchmark-deterministic.py --compact --deterministic --output /home/altf4/benchmarks/standard-ppo-100000-1k-20261028/optimization/compact-deterministic > /home/altf4/benchmarks/standard-ppo-100000-1k-20261028/optimization/compact-deterministic.log 2>&1
