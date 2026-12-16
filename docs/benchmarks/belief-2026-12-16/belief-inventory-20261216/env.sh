# Source on Raytracer from the experiment directory.
export B=/home/altf4/benchmarks/belief-20261216
export D=/home/altf4/benchmarks/belief-decks-20261216
export I=/home/altf4/benchmarks/imitation-expanded-20261214
export W=/home/altf4/benchmarks/belief-six-20261216
export O=/home/altf4/benchmarks/belief-recognition-20261216
export J=/home/altf4/benchmarks/belief-shared-20261216
source /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/env.sh
export PYTHONPATH="$J/src" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=3 TF_FORCE_GPU_ALLOW_GROWTH=true
umask 077
