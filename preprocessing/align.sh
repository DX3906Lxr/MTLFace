#!/bin/bash
# ======================================================================
# PrimateFace 批量图像对齐脚本
# ======================================================================
# 用法:
#   bash preprocessing/align.sh
#
# 可选环境变量覆盖（在调用前 export）:
#   INPUT_ROOT       原始图片根目录  (默认: ./7467318/Images)
#   OUTPUT_ROOT      对齐后输出根目录 (默认: ./7467318/Images_aligned)
#   PRIMATEFACE_DIR  PrimateFace 模型目录 (默认: ./1)
#   POINT_SCHEME     5点对齐方案, A-1 或 A-2 (默认: A-2)
#   CSV_PATH         可选 CSV 文件，若提供则只处理 CSV 中的图片
#   DEVICE           推理设备 (默认: cuda:0)
# ======================================================================

set -euo pipefail

INPUT_ROOT="${INPUT_ROOT:-./7467318/Images}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./7467318/Images_aligned}"
PRIMATEFACE_DIR="${PRIMATEFACE_DIR:-./1}"
POINT_SCHEME="${POINT_SCHEME:-A-2}"
CSV_PATH="${CSV_PATH:-}"
DEVICE="${DEVICE:-cuda:0}"

echo "======================================================================"
echo "PrimateFace 批量图像对齐"
echo "======================================================================"
echo "输入目录      : ${INPUT_ROOT}"
echo "输出目录      : ${OUTPUT_ROOT}"
echo "模型目录      : ${PRIMATEFACE_DIR}"
echo "对齐方案      : ${POINT_SCHEME}"
echo "推理设备      : ${DEVICE}"
if [ -n "${CSV_PATH}" ]; then
    echo "CSV 文件      : ${CSV_PATH}"
fi
echo "======================================================================"

# 切换到项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
cd "${PROJECT_ROOT}"

CMD="python preprocessing/preprocess.py \
    --input-root  "${INPUT_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --primateface-dir "${PRIMATEFACE_DIR}" \
    --point-scheme ${POINT_SCHEME} \
    --device ${DEVICE}"

if [ -n "${CSV_PATH}" ]; then
    CMD="${CMD} --csv-path "${CSV_PATH}""
fi

eval ${CMD}

echo ""
echo "======================================================================"
echo "对齐完成。结果已保存至: ${OUTPUT_ROOT}"
echo "======================================================================"

