#!/bin/bash
# ============================================================
# MTLFace API 服务启动脚本
# ============================================================
# 用法:
#   bash api/start.sh
#
# 可选环境变量:
#   PORT              监听端口 (默认: 8000)
#   HUMAN_CKPT_DIR    人类模型权重目录
#                     (默认: ./output/finetune/agedb/save_models)
#   HUMAN_CKPT_ITER   人类模型权重迭代次数 (默认: 5000)
#   WORKERS           uvicorn worker 数量 (默认: 1)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
cd "${PROJECT_ROOT}"

export PORT="${PORT:-8000}"
export HUMAN_CKPT_DIR="${HUMAN_CKPT_DIR:-./output/finetune/agedb/save_models}"
export HUMAN_CKPT_ITER="${HUMAN_CKPT_ITER:-5000}"
WORKERS="${WORKERS:-1}"

echo "============================================================"
echo " MTLFace API 服务"
echo "============================================================"
echo " 监听地址      : 0.0.0.0:${PORT}"
echo " Worker 数量   : ${WORKERS}"
echo " 灵长类权重    : ./output/joint/save_models (iter=100000)"
echo " 人类权重      : ${HUMAN_CKPT_DIR} (iter=${HUMAN_CKPT_ITER})"
echo " API 文档      : http://localhost:${PORT}/docs"
echo "============================================================"
echo ""

# 创建必要目录
mkdir -p api_results logs

# 启动 uvicorn
python -m uvicorn api.server:app \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --workers "${WORKERS}" \
    --log-level info

