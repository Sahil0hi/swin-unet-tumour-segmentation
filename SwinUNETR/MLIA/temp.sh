#!/bin/bash
#SBATCH --job-name="test-echo"
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --ntasks=1
#SBATCH --account=mlia
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

module purge &&
module load miniforge  &&
source /home/bue6zr/.bashrc &&
conda deactivate &&
conda activate mlia_copy

echo "HOSTNAME = $HOSTNAME"

which python
python - << 'EOF'
import numpy as np
import nibabel as nib
print("numpy:", np.__version__)
print("nibabel:", nib.__version__)
EOF

sleep 2
echo "DONE"