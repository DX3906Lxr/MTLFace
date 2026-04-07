#!/bin/bash

# 立即验证指定迭代次数的检查点

CHECKPOINT_ITER=6000  # 要验证的迭代次数

CHECKPOINT_DIR="./output_mtlface/save_models"
CSV_PATH="./dataset/test_split.csv"  # 测试集（与训练集 ID 完全互斥）
IMAGE_ROOT="./7467318"
AGE_GROUP=5
NUM_FAS_SAMPLES=50

echo "=================================="
echo "立即验证检查点: iter=$CHECKPOINT_ITER"
echo "=================================="
echo ""

# 检查检查点是否存在
if [ ! -f "$CHECKPOINT_DIR/backbone-$CHECKPOINT_ITER" ]; then
    echo "❌ 错误: 检查点不存在: $CHECKPOINT_DIR/backbone-$CHECKPOINT_ITER"
    echo ""
    echo "可用的检查点:"
    ls -lh "$CHECKPOINT_DIR"/backbone-* 2>/dev/null || echo "  没有找到任何检查点"
    exit 1
fi

echo "✓ 找到检查点: backbone-$CHECKPOINT_ITER"
echo ""
echo "开始验证..."
echo ""

# 运行验证
python validate_model.py \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --checkpoint_iter $CHECKPOINT_ITER \
    --csv_path "$CSV_PATH" \
    --image_root "$IMAGE_ROOT" \
    --age_group $AGE_GROUP \
    --num_fas_samples $NUM_FAS_SAMPLES

# 复制验证结果
if [ -f "$CHECKPOINT_DIR/validation_results.txt" ]; then
    cp "$CHECKPOINT_DIR/validation_results.txt" \
       "$CHECKPOINT_DIR/validation_results_iter${CHECKPOINT_ITER}.txt"
    echo ""
    echo "=================================="
    echo "✓ 验证完成！"
    echo "=================================="
    echo ""
    echo "结果已保存到:"
    echo "  - $CHECKPOINT_DIR/validation_results.txt"
    echo "  - $CHECKPOINT_DIR/validation_results_iter${CHECKPOINT_ITER}.txt"
    echo ""
    echo "查看结果:"
    echo "  cat $CHECKPOINT_DIR/validation_results_iter${CHECKPOINT_ITER}.txt"
else
    echo ""
    echo "⚠ 警告: 未找到验证结果文件"
fi






