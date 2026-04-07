#!/bin/bash
# ============================================================
# 阶段二：AIFR + FAS 联合训练
# 从 AIFR 单独训练的权重 warm-start
# 使用 FAS 专用数据集（fas_train.csv）训练 100000 次迭代
# 运行前请先执行:
#   python training/build_fas_dataset.py
# ============================================================

set -euo pipefail

export PYTHONWARNINGS="ignore"
export NCCL_P2P_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=OFF
export PYTORCH_ALLOC_CONF="expandable_segments:True"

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
# FR 训练集：保持使用原始 train_new.csv（ID 识别部分不变）
FR_CSV="./dataset/train_new.csv"
# FAS 训练集：由 build_fas_dataset.py 生成
FAS_CSV="./dataset/fas_train.csv"
IMAGE_ROOT="./7467318"

# ── 权重路径 ─────────────────────────────────────────────────
# AIFR 单独训练完成后的权重目录
WARMSTART_CKPT_DIR="./output/aifr/save_models"
WARMSTART_ITER="latest"  # 自动检测最新 checkpoint（50000）

# 联合训练输出目录
OUTPUT_DIR="./output/joint"

# ── 训练超参数 ───────────────────────────────────────────────
BATCH_SIZE=64
NUM_ITER=100000
IMAGE_SIZE=112
AGE_GROUP=5

LR=0.001      # 联合训练 FR 学习率为 AIFR 阶段的 1/10
WARMUP=1000
MILESTONE="40000 70000 90000"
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

FAS_GAN_LOSS_WEIGHT=75
FAS_ID_LOSS_WEIGHT=0.002
FAS_AGE_LOSS_WEIGHT=10
G_LR=5e-5
D_LR=5e-5
ROI_D_LR=1e-4
LAMBDA_PLFD_D=1.0
LAMBDA_PLFD=10.0
LAMBDA_LID=0.001

VAL_INTERVAL=5000

LOG_FILE="./logs/joint_training_$(date +%Y%m%d_%H%M%S).log"
VALIDATION_LOG="./logs/joint_validation_history.log"
mkdir -p "$(dirname "${LOG_FILE}")" "${OUTPUT_DIR}"

echo "============================================================"
echo " AIFR + FAS 联合训练"
echo " 开始时间       : $(date)"
echo " FR 训练集      : ${FR_CSV}"
echo " FAS 训练集     : ${FAS_CSV}"
echo " warm-start 目录: ${WARMSTART_CKPT_DIR}"
echo " 输出目录       : ${OUTPUT_DIR}"
echo " 迭代次数       : ${NUM_ITER}"
echo " GPU 数量       : ${NUM_GPUS}"
echo " 日志文件       : ${LOG_FILE}"
echo "============================================================"

# 检查 FAS 数据集是否已生成
if [ ! -f "${FAS_CSV}" ]; then
    echo "⚠  FAS 数据集未找到: ${FAS_CSV}"
    echo "   正在自动生成..."
    python training/build_fas_dataset.py \
        --input-csv  dataset/train_new.csv \
        --output-dir dataset
    echo "✓ FAS 数据集已生成"
fi

# 检查 AIFR 权重是否存在
if [ ! -d "${WARMSTART_CKPT_DIR}" ]; then
    echo "❌ AIFR 权重目录不存在: ${WARMSTART_CKPT_DIR}"
    echo "   请先运行: bash training/train_aifr.sh"
    exit 1
fi

TRAIN_CMD="torchrun \\
  --nproc_per_node=${NUM_GPUS} \\
  --master_port=17651 \\
  train_mtlface_primate_lite.py \\
  --train_fr \\
  --train_fas \\
  --csv_path ${FR_CSV} \\
  --fas_csv_path ${FAS_CSV} \\
  --image_root ${IMAGE_ROOT} \\
  --output_dir ${OUTPUT_DIR} \\
  --warmstart_ckpt_dir ${WARMSTART_CKPT_DIR} \\
  --warmstart_iter ${WARMSTART_ITER} \\
  --backbone_name ir50 \\
  --head_s ${HEAD_S} \\
  --head_m ${HEAD_M} \\
  --weight_decay ${WEIGHT_DECAY} \\
  --momentum ${MOMENTUM} \\
  --fr_age_loss_weight ${FR_AGE_LOSS_WEIGHT} \\
  --fr_da_loss_weight ${FR_DA_LOSS_WEIGHT} \\
  --age_group ${AGE_GROUP} \\
  --gamma ${GAMMA} \\
  --milestone ${MILESTONE} \\
  --warmup ${WARMUP} \\
  --learning_rate ${LR} \\
  --image_size ${IMAGE_SIZE} \\
  --num_iter ${NUM_ITER} \\
  --batch_size ${BATCH_SIZE} \\
  --d_lr ${D_LR} \\
  --g_lr ${G_LR} \\
  --roi_d_lr ${ROI_D_LR} \\
  --fas_gan_loss_weight ${FAS_GAN_LOSS_WEIGHT} \\
  --fas_age_loss_weight ${FAS_AGE_LOSS_WEIGHT} \\
  --fas_id_loss_weight ${FAS_ID_LOSS_WEIGHT} \\
  --pk_margin ${PK_MARGIN} \\
  --pk_loss_weight ${PK_LOSS_WEIGHT} \\
  --pk_topk ${PK_TOPK} \\
  --pk_queue_size ${PK_QUEUE_SIZE} \\
  --lambda_plfd_d ${LAMBDA_PLFD_D} \\
  --lambda_plfd ${LAMBDA_PLFD} \\
  --lambda_lid ${LAMBDA_LID} \\
  --num_worker 8 \\
  --val_interval ${VAL_INTERVAL} \\
  --amp \\
  --grad_checkpoint"

nohup stdbuf -oL -eL bash -c "${TRAIN_CMD}" 2>&1 | \
  grep --line-buffered -v "reducer.cpp" | \
  grep --line-buffered -v "FutureWarning" | \
  grep --line-buffered -v "socket.cpp" | \
  grep --line-buffered -v "UserWarning" | \
  grep --line-buffered -v "data_source" > "${LOG_FILE}" &

TRAIN_PID=$!
echo "${TRAIN_PID}" > joint_training.pid

echo ""
echo "✓ 联合训练已启动，PID: ${TRAIN_PID}"
echo "  查看日志  : tail -f ${LOG_FILE}"
echo "  停止训练  : kill \$(cat joint_training.pid)"
echo ""
echo "训练完成后，最终权重保存于: ${OUTPUT_DIR}/save_models/"
echo "  backbone-100000"
echo "  estimation_network-100000"
echo "  generator-100000"
echo "  discriminator-100000"
echo "============================================================"
