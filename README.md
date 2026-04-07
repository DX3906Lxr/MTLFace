# MTLFace — 灵长类跨年龄人脸识别与合成系统

> **模型版本**: MTLFace-Primate-Lite (AIResNetPrimateLite + CSA + FSM)  
> **支持任务**: 灵长类 AIFR/FAS 训练 · 人类面孔泛化验证 · 双端点 API 服务

---

## 目录

1. [项目结构](#项目结构)
2. [环境配置](#环境配置)
3. [数据准备](#数据准备)
4. [图像预处理](#图像预处理)
5. [训练流程](#训练流程)
   - [阶段一：AIFR 单独训练](#阶段一aifr-单独训练)
   - [阶段二：AIFR + FAS 联合训练](#阶段二aifr--fas-联合训练)
6. [人类面孔泛化验证](#人类面孔泛化验证)
7. [API 服务](#api-服务)
8. [权重说明](#权重说明)
9. [常见问题](#常见问题)

---

## 项目结构

```
MTLFace/
├── 1/                          # PrimateFace 检测/关键点模型权重
├── 7467318/                    # 灵长类数据集（原始图片）
│   └── Images/                 # 按 ID 组织的图片目录
├── 人脸数据集/                  # 人类面孔数据集
│   ├── 82bd6-main/AgeDB/
│   ├── FGNET/images/
│   └── CACD/images/CACD2000/
├── api/                        # API 服务模块
│   ├── server.py               # FastAPI 双端点服务
│   └── start.sh                # API 启动脚本
├── backbone/                   # 人脸识别 backbone
│   ├── irse.py                 # IResNet 基础网络
│   └── aifr.py                 # AIResNet + AttentionModule
├── cloud_deployment/           # 图像预处理依赖（arcface_torch/PrimateFace）
├── common/                     # 公共工具模块
│   ├── ops.py                  # age2group / human_age2group / LoggerX 等
│   ├── networks.py             # AgingModule / PatchDiscriminator
│   ├── data_prefetcher.py      # GPU 数据预取
│   ├── sampler.py              # RandomSampler
│   ├── grl.py                  # GradientReverseLayer
│   └── dataset.py              # 官方数据集加载器（参考用）
├── dataset/                    # 数据集 CSV 文件
│   ├── train_new.csv           # AIFR 训练集
│   ├── test_new.csv            # AIFR 测试集
│   ├── fas_train.csv           # FAS 训练集（由脚本生成）
│   ├── fas_test.csv            # FAS 测试集（由脚本生成）
│   ├── cross_age_test.csv      # 人类跨年龄测试集（AgeDB+FGNET+CACD）
│   └── test-set/               # 标准测试集（LFW/AgeDB-30 等）
├── head/
│   └── cosface.py              # CosFace 分类头
├── preprocessing/              # 图像预处理
│   ├── preprocess.py           # PrimateFace 批量对齐脚本
│   └── align.sh                # 对齐入口 Shell 脚本
├── primate_lite/               # Primate-Lite 模型核心代码
│   ├── __init__.py
│   ├── aifr_primate_lite.py    # AIResNetPrimateLite (CSA+FSM) backbone
│   ├── fas_primate_lite.py     # FAS 训练任务
│   ├── fr_primate_lite.py      # FR 训练任务
│   └── mtlface_primate_lite.py # 总控训练器
├── training/                   # 训练脚本
│   ├── build_fas_dataset.py    # 生成 FAS 专用数据集
│   ├── train_aifr.sh           # 阶段一：AIFR 训练（50000 iter）
│   └── train_joint.sh          # 阶段二：联合训练（100000 iter）
├── validation/                 # 验证脚本
│   ├── validate_human.sh       # 人类面孔泛化验证
│   └── finetune_human.py       # 人类数据集微调
├── output/                     # 训练输出（运行后生成）
│   ├── aifr/save_models/       # AIFR 阶段权重
│   └── joint/save_models/      # 联合训练权重
├── train_dataset.py            # 数据集加载器（MFDTrainDataset/MFDAgingDataset）
├── train_mtlface_primate_lite.py  # 训练入口（torchrun 调用）
├── validate_model_primate_lite.py # 验证器
├── mtlface_checkpoints.tar     # 官方预训练权重
└── requirements.txt            # Python 依赖
```

---

## 环境配置

```bash
# 建议 Python 3.9+，PyTorch 2.x，CUDA 11.8+
conda create -n mtlface python=3.9 -y
conda activate mtlface

# 安装 PyTorch（根据 CUDA 版本选择）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 安装其余依赖
pip install -r requirements.txt
```

**requirements.txt 主要依赖:**
```
fastapi
uvicorn[standard]
pandas
numpy
opencv-python
Pillow
tqdm
scipy
```

---

## 数据准备

### 灵长类数据集（7467318）

```
7467318/
└── Images/
    ├── 1/           # 个体 ID 目录
    │   ├── photo1.jpg
    │   └── ...
    ├── 2/
    └── ...
```

CSV 格式（`dataset/train_new.csv` / `dataset/test_new.csv`）：

```
Photo_Name,Id,Sex,dob,dob_estimated,error_dob,FaceView,FaceQual,Shootdate
20180726_id1018.jpg,1018,f,2016-04-24,True,2.0,1,2,2018-07-26
```

### 人类面孔数据集

将数据集放置到对应目录（或通过环境变量指定）：

```bash
export AGEDB_DIR=/path/to/AgeDB
export FGNET_DIR=/path/to/FGNET/images
export CACD_DIR=/path/to/CACD/images/CACD2000
```

默认路径：
- `./人脸数据集/82bd6-main/AgeDB`
- `./人脸数据集/FGNET/images`
- `./人脸数据集/CACD/images/CACD2000`

### 构建 FAS 专用数据集

在联合训练前，先运行以下命令生成 FAS 训练集和测试集：

```bash
# 默认参数：幼年 ≤5岁，成年 ≥12岁，阈值 80%
python training/build_fas_dataset.py \
    --input-csv  dataset/train_new.csv \
    --output-dir dataset

# 自定义参数
python training/build_fas_dataset.py \
    --input-csv  dataset/train_new.csv \
    --output-dir dataset \
    --young-max  5.0 \
    --old-min    12.0 \
    --threshold  0.80
```

**输出：**
- `dataset/fas_train.csv` — FAS 训练集（幼年+成年照片，ID 互斥）
- `dataset/fas_test.csv`  — FAS 测试集（中间时期 5~12 岁，ID 互斥）

---

## 图像预处理

使用 PrimateFace 模型对灵长类图片进行人脸检测和对齐（112×112）：

```bash
# 基本用法
bash preprocessing/align.sh

# 自定义路径
INPUT_ROOT=./7467318/Images \
OUTPUT_ROOT=./7467318/Images_aligned \
PRIMATEFACE_DIR=./1 \
POINT_SCHEME=A-2 \
bash preprocessing/align.sh

# 仅处理 CSV 中列出的图片
CSV_PATH=./dataset/train_new.csv bash preprocessing/align.sh
```

**环境变量说明：**

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `INPUT_ROOT` | `./7467318/Images` | 原始图片根目录 |
| `OUTPUT_ROOT` | `./7467318/Images_aligned` | 对齐输出目录 |
| `PRIMATEFACE_DIR` | `./1` | PrimateFace 模型目录 |
| `POINT_SCHEME` | `A-2` | 5点对齐方案（A-1/A-2）|
| `CSV_PATH` | （空）| 若提供则只处理 CSV 中的图片 |
| `DEVICE` | `cuda:0` | 推理设备 |

> **注意：** 预处理依赖 `cloud_deployment/arcface_torch` 中的 PrimateFace 对齐器。
> 训练时 `image_root` 指向对齐后的目录（`Images_aligned`）。

---

## 训练流程

### 阶段一：AIFR 单独训练

加载官方 `mtlface_checkpoints.tar` 权重，训练 50000 次迭代：

```bash
bash training/train_aifr.sh
```

**关键配置（在脚本顶部修改）：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TRAIN_CSV` | `dataset/train_new.csv` | 训练集 |
| `VAL_CSV` | `dataset/test_new.csv` | 验证集 |
| `IMAGE_ROOT` | `./7467318` | 图片根目录 |
| `WARMSTART_TAR` | `./mtlface_checkpoints.tar` | 官方预训练权重 |
| `OUTPUT_DIR` | `./output/aifr` | 权重输出目录 |
| `NUM_ITER` | `50000` | 训练迭代次数 |
| `BATCH_SIZE` | `64` | 批次大小 |
| `LR` | `0.01` | 初始学习率 |
| `AGE_GROUP` | `5` | 年龄组数量 |

**监控训练：**
```bash
tail -f logs/aifr_training_*.log

# 停止训练
kill $(cat aifr_training.pid)
```

**输出权重：**
```
output/aifr/save_models/
├── backbone-50000
├── estimation_network-50000
├── head-50000
├── da_discriminator-50000
└── training.log
```

---

### 阶段二：AIFR + FAS 联合训练

从 AIFR 阶段权重 warm-start，训练 100000 次迭代：

```bash
# 确保已生成 FAS 数据集
python training/build_fas_dataset.py

# 开始联合训练
bash training/train_joint.sh
```

**关键配置：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `FR_CSV` | `dataset/train_new.csv` | FR 训练集 |
| `FAS_CSV` | `dataset/fas_train.csv` | FAS 训练集 |
| `WARMSTART_CKPT_DIR` | `./output/aifr/save_models` | AIFR 权重目录 |
| `OUTPUT_DIR` | `./output/joint` | 联合训练输出 |
| `NUM_ITER` | `100000` | 迭代次数 |
| `LR` | `0.001` | FR 学习率（AIFR 阶段 1/10）|
| `G_LR` | `5e-5` | Generator 学习率 |
| `D_LR` | `5e-5` | Discriminator 学习率 |

**监控训练：**
```bash
tail -f logs/joint_training_*.log

# 停止训练
kill $(cat joint_training.pid)
```

**输出权重：**
```
output/joint/save_models/
├── backbone-100000
├── estimation_network-100000
├── generator-100000
├── discriminator-100000
├── roi_discriminator-100000
└── training.log
```

---

## 人类面孔泛化验证

### 零样本验证（直接使用联合训练权重）

```bash
bash validation/validate_human.sh --zero-shot-only
```

### 完整流程（零样本验证 + 微调 + 微调后验证）

```bash
bash validation/validate_human.sh
```

**前置条件：**
1. 联合训练权重存在于 `output/joint/save_models/`
2. `dataset/cross_age_test.csv` 存在（用于生成三数据集子集 CSV）
3. 人类数据集已放置到对应目录

**输出结构：**
```
validation/results_human_YYYYMMDD_HHMMSS/
├── results_AgeDB_zeroshot.txt
├── results_FGNET_zeroshot.txt
├── results_CACD_zeroshot.txt
├── finetuned/
│   ├── agedb/save_models/      # AgeDB 微调权重
│   ├── fgnet/save_models/      # FGNET 微调权重
│   └── cacd/save_models/       # CACD 微调权重
└── summary.txt                 # 汇总对比报告
```

### 单独微调某个数据集

```bash
python validation/finetune_human.py \
    --dataset-name   AgeDB \
    --train-csv      dataset/train_agedb.csv \
    --test-csv       dataset/test_agedb.csv \
    --image-root     dataset \
    --joint-ckpt-dir output/joint/save_models \
    --joint-iter     100000 \
    --output-dir     output/finetune/agedb \
    --num-iter       5000 \
    --batch-size     32 \
    --lr             1e-4
```

---

## API 服务

### 启动服务

```bash
# 默认启动（端口 8000）
bash api/start.sh

# 自定义配置
PORT=8080 \
HUMAN_CKPT_DIR=./output/finetune/agedb/save_models \
HUMAN_CKPT_ITER=5000 \
bash api/start.sh
```

服务启动后访问 `http://localhost:8000/docs` 查看交互式 API 文档。

---

### 端点一：灵长类面孔检索

**`POST /api/primate/retrieve`**

接收灵长类面孔图片，返回数据库中相似个体的照片列表以及各年龄组合成图。

**权重：** `output/joint/save_models/backbone-100000`

```bash
curl -X POST http://localhost:8000/api/primate/retrieve \
  -F "file=@/path/to/query.jpg" \
  -F "similarity_threshold=0.5" \
  -F "top_k=10"
```

**响应示例：**
```json
{
  "query_age": 3.2,
  "query_group": 0,
  "retrieved_photos": [
    {
      "id": 42,
      "photo_name": "20190501_id42.jpg",
      "age": 3.1,
      "group": 0,
      "similarity": 0.9123,
      "is_placeholder": false
    }
  ],
  "synthesized_images": [
    "base64_group0...",
    "base64_group1...",
    "base64_group2...",
    "base64_group3...",
    "base64_group4..."
  ]
}
```

---

### 端点二：人类面孔年龄合成

**`POST /api/human/synthesize`**

接收人类面孔图片，返回 30\~45岁、45\~60岁、60\~75岁 三个年龄段的合成图。
无对应年龄组时返回 `null`。

**权重：** `output/finetune/agedb/save_models/backbone-5000`（由 `HUMAN_CKPT_DIR` 控制）

```bash
curl -X POST http://localhost:8000/api/human/synthesize \
  -F "file=@/path/to/face.jpg"
```

**响应示例：**
```json
{
  "synthesized": [
    {"age_range": "30~45岁", "image_b64": "base64..."},
    {"age_range": "45~60岁", "image_b64": "base64..."},
    {"age_range": "60~75岁", "image_b64": null}
  ]
}
```

---

### 健康检查

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "primate_loaded": true,
  "human_loaded": true,
  "gpu_available": true
}
```

---

## 权重说明

| 权重文件 | 来源 | 用途 |
|----------|------|------|
| `mtlface_checkpoints.tar` | 官方预训练 | AIFR 阶段 warm-start |
| `output/aifr/save_models/backbone-50000` | 阶段一训练 | AIFR 收敛权重 |
| `output/joint/save_models/backbone-100000` | 阶段二训练 | 灵长类 API 权重 |
| `output/joint/save_models/generator-100000` | 阶段二训练 | 灵长类年龄合成 |
| `output/finetune/{dataset}/save_models/backbone-5000` | 微调 | 人类 API 权重 |

**权重加载对应关系（官方 tar）：**
- `encoder.*` → `backbone`（strict=False，允许 CSA 新参数）
- `estimation_network` 从头训练（官方 age_group=7 与本项目 age_group=5 不兼容）

---

## 常见问题

**Q: 训练时提示 `FAS 数据集未找到`？**  
A: 先运行 `python training/build_fas_dataset.py` 生成 `dataset/fas_train.csv`。

**Q: API 启动后 `human_loaded: false`？**  
A: 需先完成人类面孔微调（`bash validation/validate_human.sh`）生成微调权重。  
   或通过环境变量指向已有权重：  
   `HUMAN_CKPT_DIR=./output/joint/save_models HUMAN_CKPT_ITER=100000 bash api/start.sh`

**Q: 多卡训练报 NCCL 错误？**  
A: 设置 `export NCCL_P2P_DISABLE=1`（已在训练脚本中设置）。

**Q: 如何恢复中断的训练？**  
A: 修改训练脚本中的 `RESTORE_ITER` 为最新保存的 checkpoint 编号，重新运行即可。

**Q: `validate_human.sh` 中微调的训练集从哪来？**  
A: 脚本会查找 `dataset/train_{agedb,fgnet,cacd}.csv`。若不存在则跳过微调，直接用
   联合训练权重进行零样本验证。可参考 `cross_age_train.csv` 按数据集来源拆分生成。

---

## 完整执行顺序

```bash
# 1. 环境配置
pip install -r requirements.txt

# 2. 图像预处理（可选，若图片已对齐可跳过）
bash preprocessing/align.sh

# 3. 生成 FAS 数据集
python training/build_fas_dataset.py

# 4. AIFR 单独训练（50000 迭代）
bash training/train_aifr.sh

# 5. AIFR + FAS 联合训练（100000 迭代）
bash training/train_joint.sh

# 6. 人类面孔泛化验证与微调
bash validation/validate_human.sh

# 7. 启动 API 服务
bash api/start.sh
```
