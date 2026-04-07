#!/bin/bash
# ============================================================
# 人类面孔泛化验证脚本
# Step 1: 加载联合训练权重，对 AgeDB/FGNET/CACD 进行零样本验证
# Step 2: 对三个数据集分别进行微调，再验证
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
cd "${PROJECT_ROOT}"

# ── 权重配置 ─────────────────────────────────────────────────
# 联合训练完成后的权重目录
JOINT_CKPT_DIR="${JOINT_CKPT_DIR:-./output/joint/save_models}"
JOINT_ITER="${JOINT_ITER:-100000}"

# 微调输出根目录
FINETUNE_ROOT="./output/finetune"

# ── 数据集路径（与 validate_cross_age_datasets.sh 一致）──────
IMAGE_ROOT="./dataset"
AGEDB_CSV="./dataset/test_agedb.csv"
FGNET_CSV="./dataset/test_fgnet.csv"
CACD_CSV="./dataset/test_cacd.csv"
CROSS_AGE_CSV="./dataset/cross_age_test.csv"

# AgeDB/FGNET/CACD 训练集 CSV（用于微调）
AGEDB_TRAIN_CSV="./dataset/train_agedb.csv"
FGNET_TRAIN_CSV="./dataset/train_fgnet.csv"
CACD_TRAIN_CSV="./dataset/train_cacd.csv"

AGE_GROUP=5
NUM_FAS_SAMPLES=50

# 输出目录
OUTPUT_DIR="./validation/results_human_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUTPUT_DIR}" "${FINETUNED_ROOT:-${FINETUNED_ROOT:=${FINETUNED_ROOT:-${OUTPUT_DIR}/finetuned}}}"
FINETUNE_ROOT="${OUTPUT_DIR}/finetuned"
mkdir -p "${FINETUNED_ROOT:-${FINETUNED_ROOT:=${FINETUNE_ROOT}}}"
FINETUNE_ROOT="${OUTPUT_DIR}/finetuned"

# ── 帮助 ─────────────────────────────────────────────────────
usage() {
    echo "用法: bash validation/validate_human.sh [--zero-shot-only] [--skip-fas] [--help]"
    echo "  --zero-shot-only  仅做零样本验证，跳过微调"
    echo "  --skip-fas        跳过 FAS 验证（加速）"
    echo "  --help            显示此帮助"
}

ZERO_SHOT_ONLY=0
SKIP_FAS=0
for arg in "$@"; do
    case $arg in
        --zero-shot-only) ZERO_SHOT_ONLY=1 ;;
        --skip-fas)       SKIP_FAS=1 ;;
        --help|-h)        usage; exit 0 ;;
    esac
done

echo "============================================================"
echo " 人类面孔泛化验证"
echo " 联合训练权重 : ${JOINT_CKPT_DIR} (iter=${JOINT_ITER})"
echo " 结果目录     : ${OUTPUT_DIR}"
echo "============================================================"
echo ""

# ── Step 1: 生成人类数据集子集 CSV ───────────────────────────
echo "[Step 1] 生成 AgeDB / FGNET / CACD 测试子集 CSV..."
python3 - <<'PYEOF'
import os, re, pandas as pd

csv_path = './dataset/cross_age_test.csv'
if not os.path.exists(csv_path):
    print(f"  ⚠ 未找到 cross_age_test.csv，跳过子集生成")
    exit(0)

df = pd.read_csv(csv_path)

def classify(p):
    stem = p.rsplit('.', 1)[0]
    last = stem.split('_')[-1]
    if re.match(r'^\d{3}[Aa]', p):   return 'FGNET'
    elif last in ('m', 'f'):          return 'AgeDB'
    elif re.match(r'^\d{4,}$', last): return 'CACD'
    return 'OTHER'

df['_ds'] = df['Photo_Name'].apply(classify)
for ds in ['AgeDB', 'FGNET', 'CACD']:
    sub = df[df['_ds'] == ds].drop(columns=['_ds']).reset_index(drop=True)
    out = f'./dataset/test_{ds.lower()}.csv'
    sub.to_csv(out, index=False)
    print(f'  {ds}: {len(sub)} 张图像，{sub["Id"].nunique()} 个 ID -> {out}')
PYEOF
echo ""

# ── Step 2: 检查权重 ─────────────────────────────────────────
echo "[Step 2] 检查联合训练权重..."
missing=0
for wf in "backbone-${JOINT_ITER}" "estimation_network-${JOINT_ITER}" "generator-${JOINT_ITER}"; do
    if [ -f "${JOINT_CKPT_DIR}/${wf}" ]; then
        echo "  ✓ ${wf}"
    else
        echo "  ✗ 缺失: ${JOINT_CKPT_DIR}/${wf}"
        missing=$((missing + 1))
    fi
done
if [ "${missing}" -gt 0 ]; then
    echo "❌ 权重文件缺失，请先完成联合训练"
    exit 1
fi
echo ""

# ── 验证函数 ─────────────────────────────────────────────────
run_validation() {
    local DS_NAME=$1
    local CKPT_DIR=$2
    local CKPT_ITER=$3
    local CSV_FILE=$4
    local RESULT_FILE="${OUTPUT_DIR}/results_${DS_NAME}.txt"

    echo "------------------------------------------------------------"
    echo " 验证: ${DS_NAME}  (iter=${CKPT_ITER})"
    echo " CSV : ${CSV_FILE}"
    echo "------------------------------------------------------------"

    FAS_ARGS="--num_fas_samples ${NUM_FAS_SAMPLES}"
    [ "${SKIP_FAS}" -eq 1 ] && FAS_ARGS="--num_fas_samples 0"

    python validate_model_primate_lite.py \
        --checkpoint_dir  "${CKPT_DIR}" \
        --checkpoint_iter "${CKPT_ITER}" \
        --csv_path        "${CSV_FILE}" \
        --image_root      "${IMAGE_ROOT}" \
        --age_group       "${AGE_GROUP}" \
        --use_human_age_group \
        ${FAS_ARGS} \
        2>&1 | tee "${OUTPUT_DIR}/log_${DS_NAME}.txt"

    if [ -f "${CKPT_DIR}/validation_results.txt" ]; then
        cp "${CKPT_DIR}/validation_results.txt" "${RESULT_FILE}"
    fi
    echo ""
}

# ── Step 3: 零样本验证（直接使用联合训练权重）────────────────
echo "[Step 3] 零样本泛化验证（联合训练权重 iter=${JOINT_ITER}）"
run_validation "AgeDB_zeroshot" "${JOINT_CKPT_DIR}" "${JOINT_ITER}" "${AGEDB_CSV}"
run_validation "FGNET_zeroshot" "${JOINT_CKPT_DIR}" "${JOINT_ITER}" "${FGNET_CSV}"
run_validation "CACD_zeroshot"  "${JOINT_CKPT_DIR}" "${JOINT_ITER}" "${CACD_CSV}"

if [ "${ZERO_SHOT_ONLY}" -eq 1 ]; then
    echo "--zero-shot-only 模式，跳过微调步骤"
else
    # ── Step 4: 分别微调三个数据集 ───────────────────────────
    echo "[Step 4] 对三个人类数据集分别进行微调..."

    for DS in AgeDB FGNET CACD; do
        DS_LOWER=$(echo "${DS}" | tr '[:upper:]' '[:lower:]')
        TRAIN_CSV="./dataset/train_${DS_LOWER}.csv"
        TEST_CSV="./dataset/test_${DS_LOWER}.csv"
        FT_OUTPUT="${FINETUNE_ROOT}/${DS_LOWER}"
        mkdir -p "${FT_OUTPUT}"

        echo "------------------------------------------------------------"
        echo " 微调数据集: ${DS}"
        echo " 训练集: ${TRAIN_CSV}"
        echo " 输出  : ${FT_OUTPUT}"
        echo "------------------------------------------------------------"

        python validation/finetune_human.py \
            --dataset-name   "${DS}" \
            --train-csv      "${TRAIN_CSV}" \
            --test-csv       "${TEST_CSV}" \
            --image-root     "${IMAGE_ROOT}" \
            --joint-ckpt-dir "${JOINT_CKPT_DIR}" \
            --joint-iter     "${JOINT_ITER}" \
            --output-dir     "${FT_OUTPUT}" \
            --age-group      "${AGE_GROUP}" \
            --num-iter       5000 \
            --batch-size     32 \
            --lr             1e-4 \
            --num-fas-samples "${NUM_FAS_SAMPLES}"
        echo ""
    done
fi

# ── Step 5: 汇总 ─────────────────────────────────────────────
echo "[Step 5] 生成汇总报告..."
python3 - <<PYEOF
import os, re

OUTPUT_DIR = '${OUTPUT_DIR}'
datasets = ['AgeDB_zeroshot', 'FGNET_zeroshot', 'CACD_zeroshot']

def extract_metrics(f):
    m = {}
    if not os.path.exists(f): return m
    for line in open(f, encoding='utf-8'):
        line = line.strip()
        # Age MAE: 支持 "年龄估计MAE: X.XX 岁" 和 "Age MAE: X.XX"
        if ('MAE' in line or '年龄估计MAE' in line):
            v = re.search(r'([\d.]+)', line)
            if v: m['Age MAE'] = float(v.group(1))
        # 年龄组准确率: "年龄组分类准确率: XX.XX%"
        if '年龄组分类准确率' in line or 'Age Group Acc' in line:
            v = re.search(r'([\d.]+)%', line)
            if v: m['AgeGroup Acc'] = float(v.group(1))
        # Cross-Age Acc: "Cross-Age Acc : XX.XX%"
        if 'Cross-Age' in line and ('Acc' in line or 'Accuracy' in line):
            v = re.search(r'([\d.]+)%', line)
            if v: m['Cross-Age Acc'] = float(v.group(1))
        # TAR@FAR: "TAR@FAR=0.1%  : XX.XX%"
        if 'TAR@FAR' in line:
            v = re.search(r'([\d.]+)%\s*$', line)
            if v: m['TAR@FAR=0.1%'] = float(v.group(1))
        # Rank-1: "Rank-1        : XX.XX%"
        if 'Rank-1' in line:
            v = re.search(r'([\d.]+)%', line)
            if v: m['Rank-1'] = float(v.group(1))
    return m

summary = os.path.join(OUTPUT_DIR, 'summary.txt')
with open(summary, 'w', encoding='utf-8') as f:
    f.write('=' * 70 + '\n')
    f.write('  人类面孔泛化验证汇总\n')
    f.write('=' * 70 + '\n\n')
    keys = ['Age MAE', 'AgeGroup Acc', 'Cross-Age Acc', 'TAR@FAR=0.1%', 'Rank-1']
    col_w = 20
    header = f'{"指标":<22}' + ''.join(f'{d:>{col_w}}' for d in datasets)
    f.write(header + '\n')
    f.write('-' * (22 + col_w * len(datasets)) + '\n')
    for key in keys:
        row = f'{key:<22}'
        for ds in datasets:
            rf = os.path.join(OUTPUT_DIR, f'results_{ds}.txt')
            m = extract_metrics(rf)
            val = m.get(key)
            if val is None: row += f'{"N/A":>{col_w}}'
            elif key == 'Age MAE': row += f'{val:>{col_w-3}.2f} 岁'
            else: row += f'{val:>{col_w-1}.2f}%'
        f.write(row + '\n')
    f.write('\n')
print(open(summary, encoding='utf-8').read())
print(f'汇总报告: {summary}')
PYEOF

echo "============================================================"
echo " 验证完成！结果目录: ${OUTPUT_DIR}/"
echo "============================================================"

