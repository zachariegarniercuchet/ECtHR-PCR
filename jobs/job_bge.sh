#!/bin/bash
#SBATCH --job-name=bge_sum
#SBATCH --account=def-azouaq
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err


# Load any modules you need (if required)
# module load python/3.10
module load StdEnv/2023 gcc/12.3 cuda/12.6
module load faiss/1.12.0

# Prevent user site-packages interference
export PYTHONNOUSERSITE=1
unset PIP_USER

# If you're using a virtual environment, activate it
source ~/myenv/bin/activate

# Verify we're using the right Python
echo "Python executable: $(which python)"
echo "Python location: $(python -c 'import sys; print(sys.executable)')"

# Print some info about the job
echo "Starting job at $(date)"
echo "Running on node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "GPU Memory:"
nvidia-smi

# Run your Python script
python bge_baseline.py --strategy sum --cache_dir ./bge_cache/exp3_chunk --batch_size 32 --max_tokens 8192

echo "Job finished at $(date)"