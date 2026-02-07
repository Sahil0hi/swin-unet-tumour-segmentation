#!/bin/bash

# --- this job will be run on any available node
# and simply output the node's hostname to
# my_job.output
#SBATCH --job-name="SWIN-UNETR MLIA Train"
#SBATCH --error="./new_logs/job-%j-swin_train_script.err"
#SBATCH --output="./new_logs/job-%j-swin_train_script.output"
#SBATCH --partition="gpu"
#SBATCH --gres=gpu:2
#SBATCH --time=3-00:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --account="mlia"

DATA_PATH="/standard/mlia/Team_9/Segmentation_data"
PRETRAINED_DIR="/standard/mlia/Team_9/swin-unetr-finetuning/SwinUNETR/MLIA/pretrained_models"
PRETRAINED_PATH="fold1_f48_ep300_4gpu_dice0_9059/model.pt"
SPATIAL_DIM=2
exp_name="mlia_run_${SLURM_JOB_ID}"
fold_num=0
window_size_num=7
roi_size=128


module purge &&
module load miniforge  &&
source /home/bue6zr/.bashrc  &&
echo "$HOSTNAME" &&
conda deactivate &&
conda activate mlia

python -u main.py \
    --data_dir="$DATA_PATH" \
    --fold=$fold_num \
    --distributed \
    --spatial_dims=$SPATIAL_DIM \
    --pretrained_dir="$PRETRAINED_DIR" \
    --pretrained_model_name="$PRETRAINED_PATH" \
    --logdir=$exp_name \
    --save_checkpoint \
    --val_every=5 \
    --noamp \
    --use_checkpoint \
    --roi_x=$roi_size \
    --roi_y=$roi_size \
    --in_channels=1 \
    --out_channels=4 \
    --max_epochs=800 \
    --window_size=$window_size_num \
    --optim_lr=0.0008 \
    --infer_overlap=0.7
# python -u main.py --data_dir="$DATA_PATH" --fold=0 --distributed --spatial_dims=$SPATIAL_DIM --logdir=$exp_name --save_checkpoint --val_every=5 --noamp --use_checkpoint --roi_x=128 --roi_y=128 --in_channels=1 --out_channels=4 &&

echo "Done" &&
exit
