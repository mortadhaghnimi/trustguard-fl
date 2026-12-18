#!/bin/bash
#SBATCH --array=0-4
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
seed=$(python -c 'import json,os;print(json.load(open("configs/hpc.json"))["seeds"][int(os.environ["SLURM_ARRAY_TASK_ID"])])')
python -m scripts.run configs/hpc.json --out runs/hpc --seed "$seed"
