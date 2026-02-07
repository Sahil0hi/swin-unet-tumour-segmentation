#!/bin/bash

# --- this job will be run on any available node
# and simply output the node's hostname to
# my_job.output
#SBATCH --job-name="SWIN-UNETR MLIA TEST"
#SBATCH --error="./logs/job-%j-swin_test_script.err"
#SBATCH --output="./logs/job-%j-swin_test_script.output"
#SBATCH --partition="gpu"
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --account="mlia"

DATA_PATH="/standard/mlia/Team_9/Segmentation_data"
PRETRAINED_DIR="/standard/mlia/Team_9/swin-unetr-finetuning/SwinUNETR/MLIA/runs/mlia_run_6583139__12_08_17_30/"
PRETRAINED_PATH="model.pt"
SPATIAL_DIM=2
exp_name="mlia_infer_${SLURM_JOB_ID}"
window_size_num=7
roi_size=128


module purge &&
module load miniforge  &&
source /home/bue6zr/.bashrc  &&
echo "$HOSTNAME" &&
conda deactivate &&
conda activate mlia_copy &&

python -u test.py --data_dir="$DATA_PATH" \
    --spatial_dims=$SPATIAL_DIM  \
    --pretrained_dir="$PRETRAINED_DIR" \
    --pretrained_model_name="$PRETRAINED_PATH" \
    --exp_name=$exp_name \
    --save_predictions \
    --roi_x=$roi_size \
    --roi_y=$roi_size \
    --in_channels=1 \
    --out_channels=4 \
    --window_size=$window_size_num \
    --infer_overlap=0.7

echo "Done" &&
exit
