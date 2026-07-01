#!/bin/bash
# Wait for GPU memory (need ~6GB for SAM2 precompute)
while true; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if [ "$FREE" -ge 6000 ]; then
        echo "$(date): GPU memory: ${FREE}MB - starting"
        break
    fi
    echo "$(date): Waiting for GPU... free=${FREE}MB"
    sleep 60
done

cd "/home/hvusynh2/nguyenduong/MedSAM2 a/MedSAM2/"

export SAM2_CONFIG="configs/sam2.1_hiera_t512"
export SAM2_CKPT="checkpoints/sam2.1_hiera_tiny.pt"
PYTHON="/home/hvusynh2/conda_envs/medsam2_anno/bin/python"

# Phase 1: Precompute features
echo "=== PHASE 1: PRECOMPUTE ===" | tee results/train_newdata.log
$PYTHON precompute_only.py --splits train val --flips 2>&1 | tee -a results/train_newdata.log

if [ -f newdata_real/cache_done.txt ]; then
    echo "=== PHASE 2: TRAIN ===" | tee -a results/train_newdata.log
    $PYTHON newdata_pipeline.py train \
        --epochs 40 --batch 8 --grid 64 --lr 1e-4 --wd 1e-4 --min_pos 3 \
        --thr 0.5 --seed 0 --ckpt_out checkpoints/detector_newdata_real.pt 2>&1 | tee -a results/train_newdata.log

    echo "=== PHASE 3: EVAL ===" | tee -a results/train_newdata.log
    $PYTHON newdata_pipeline.py eval --split test --ckpt checkpoints/detector_newdata_real.pt 2>&1 | tee -a results/train_newdata.log
fi

echo "=== ALL DONE ===" | tee -a results/train_newdata.log
