#!/bin/bash
# ============================================================
# 阶段一：AIFR 单独训练
# 使用 train_new.csv 训练集，加载官方 mtlface_checkpoints.tar
# 训练 50000 次迭代，仅优化 backbone + head + estimation_network
# ============================================================

set -euo pipefail

export PYTHONWARNINGS="ignore"
export NCCL_P2P_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=OFF
export PYTORCH_ALLOC_CONF="expandable_segments:True"

# 切换到项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
cd "${PROJECT_ROOT}"

# ── GPU 自动检测 ─────────────────────────────────────────────
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
if [ "${NUM_GPUS}" -eq 0 ]; then
    echo "❌ 未检测到可用 GPU，退出"
    exit 1
fi
CUDA_VISIBLE_DEVICES=$(seq -s',' 0 $((NUM_GPUS - 1)))
export CUDA_VISIBLE_DEVICES
echo "✓ 检测到 ${NUM_GPUS} 张 GPU，CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

# ── 数据集路径 ───────────────────────────────────────────────
TRAIN_CSV="./dataset/train_new.csv"
VAL_CSV="./dataset/test_new.csv"
IMAGE_ROOT="./7467318"

# ── 模型权重 ─────────────────────────────────────────────────
WARMSTART_TAR="./mtlface_checkpoints.tar"  # 官方预训练权重
OUTPUT_DIR="./output/aifr"

# ── 训练超参数 ───────────────────────────────────────────────
BATCH_SIZE=64
NUM_ITER=50000
IMAGE_SIZE=112
AGE_GROUP=5

LR=0.01
WARMUP=1000
MILESTONE="20000 35000 45000"
GAMMA=0.1

HEAD_S=64
HEAD_M=0.35
WEIGHT_DECAY=5e-4
MOMENTUM=0.9

FR_AGE_LOSS_WEIGHT=0.01
FR_DA_LOSS_WEIGHT=0.02
PK_MARGIN=0.15
PK_LOSS_WEIGHT=0.10
PK_TOPK=5
PK_QUEUE_SIZE=4096

VAL_INTERVAL=5000

LOG_FILE="./logs/aifr_training_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "${LOG_FILE}")" "${OUTPUT_DIR}"

echo "============================================================"
echo " AIFR 单独训练"
echo " 开始时间     : $(date)"
echo " 训练集 CSV   : ${TRAIN_CSV}"
echo " 验证集 CSV   : ${VAL_CSV}"
echo " 官方权重     : ${WARMSTART_TAR}"
echo " 输出目录     : ${OUTPUT_DIR}"
echo " 迭代次数     : ${NUM_ITER}"
echo " GPU 数量     : ${NUM_GPUS}"
echo " 日志文件     : ${LOG_FILE}"
echo "============================================================"

TRAIN_CMD="torchrun \
  --nproc_per_node=${NUM_GPUS} \
  --master_port=17650 \
  train_mtlface_primate_lite.py \
  --train_fr \
  --csv_path ${TRAIN_CSV} \
  --image_root ${IMAGE_ROOT} \
  --output_dir ${OUTPUT_DIR} \
  --warmstart_tar ${WARMSTART_TAR} \
  --backbone_name ir50 \
  --head_s ${HEAD_S} \
  --head_m ${HEAD_M} \
  --weight_decay ${WEIGHT_DECAY} \
  --momentum ${MOMENTUM} \
  --fr_age_loss_weight ${FR_AGE_LOSS_WEIGHT} \
  --fr_da_loss_weight ${FR_DA_LOSS_WEIGHT} \
  --age_group ${AGE_GROUP} \
  --gamma ${GAMMA} \
  --milestone ${MILESTONE} \
  --warmup ${WARMUP} \
  --learning_rate ${LR} \
  --image_size ${IMAGE_SIZE} \
  --num_iter ${NUM_ITER} \
  --batch_size ${BATCH_SIZE} \
  --pk_margin ${PK_MARGIN} \
  --pk_loss_weight ${PK_LOSS_WEIGHT} \
  --pk_topk ${PK_TOPK} \
  --pk_queue_size ${PK_QUEUE_SIZE} \
  --num_worker 8 \
  --val_interval ${VAL_INTERVAL} \
  --amp \
  --grad_checkpoint"

nohup stdbuf -oL -eL bash -c "${TRAIN_CMD}" 2>&1 | \
  grep --line-buffered -v "reducer.cpp" | \
  grep --line-buffered -v "FutureWarning" | \
  grep --line-buffered -v "create_graph" | \
  grep --line-buffered -v "socket.cpp" | \
  grep --line-buffered -v "UserWarning" | \
  grep --line-buffered -v "data_source" > "${LOG_FILE}" &

TRAIN_PID=$!
echo "${TRAIN_PID}" > aifr_training.pid

echo ""
echo "✓ AIFR 训练已启动，PID: ${TRAIN_PID}"
echo "  查看日志: tail -f ${LOG_FILE}"
echo "  停止训练: kill \$(cat aifr_training.pid)"
echo ""
echo "训练完成后，权重保存于: ${OUTPUT_DIR}/save_models/"
echo "  backbone-50000"
echo "  estimation_network-50000"
echo "  等..."
echo "============================================================"

