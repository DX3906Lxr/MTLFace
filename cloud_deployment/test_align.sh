#!/bin/bash
cd /workspace/InsightFace/cloud_deployment
python test_preprocessing.py \
    --image "/workspace/InsightFace/数据集/7467318/Images/20150520_id1_3.jpg" \
    --primateface-dir /workspace/InsightFace/1 \
    --point-scheme A-2

