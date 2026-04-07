# MTLFace-Primate-Lite 完整模型架构详解

## 📋 目录

1. [整体架构概览](#整体架构概览)
2. [训练阶段划分](#训练阶段划分)
3. [数据流程详解](#数据流程详解)
4. [AIFR 模块详解](#aifr-模块详解)
5. [FAS 模块详解](#fas-模块详解)
6. [损失函数详解](#损失函数详解)
7. [推理流程](#推理流程)

---

## 🏗️ 整体架构概览

```
┌─────────────────────────────────────────────────────────────────────────┐
│              MTLFace-Primate-Lite                                        │
│   灵长类跨年龄人脸识别（AIFR）与人脸年龄合成（FAS）多任务学习系统           │
└─────────────────────────────────────────────────────────────────────────┘

---

## 🎨 FAS 模块详解

### AgingModule (Generator) 完整结构

```
输入:
  source_img    [B, 3, 112, 112]   ← 源图像
  x_1           [B, 64, 112, 112]  ← backbone skip connection 1
  x_2           [B, 64,  56,  56]  ← backbone skip connection 2
  x_3           [B, 128, 28,  28]  ← backbone skip connection 3
  x_4           [B, 256, 14,  14]  ← backbone skip connection 4
  x_5           [B, 512,  7,   7]  ← backbone block4 输出
  x_id          [B, 512,  7,   7]  ← FSM 身份特征
  x_age         [B, 512,  7,   7]  ← FSM 年龄特征 (未使用)
  condition     [B]                ← 目标年龄组 (0~4)


┌─────────────────────────────────────────────────────────────────────────┐
│  Step 1: 身份特征降维 + 年龄条件路由                                      │
│                                                                         │
│  age_group=5, sigma=0.1, unit_count=128                                │
│  conv_dim = int((5 - 4×0.1) × 128) = int(4.6 × 128) = 588             │
│                                                                         │
│  conv1:                                                                 │
│    Conv2d(512→588, 1×1) → BN(588) → PReLU(588)                        │
│    x_id: [B, 588, 7, 7]                                                │
│         ↓                                                               │
│  TaskRouter (routing 入口):                                             │
│    unit_mapping: [5, 588]  ← 每个年龄组激活不同的通道子集               │
│    mask = unit_mapping[condition]  → [B, 588, 1, 1]                   │
│    x_id = x_id × mask   ← 按目标年龄组屏蔽无关通道                     │
│    x_id: [B, 588, 7, 7]                                                │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 2: 年龄条件残差变换 (4 × ResidualBlock)                            │
│                                                                         │
│  每个 ResidualBlock:                                                    │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  x → Conv2d(588→588, 3×3) → BN → TaskRouter1 → PReLU        │     │
│  │    → Conv2d(588→588, 3×3) → BN → TaskRouter2                │     │
│  │    → PReLU(x + residual)                                     │     │
│  │                                                               │     │
│  │  TaskRouter 在每次卷积后根据 condition 屏蔽无关通道            │     │
│  │  确保每个年龄组走不同的"特征路径"                              │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  4个 ResidualBlock 串联后: [B, 588, 7, 7]                              │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 3: 还原到 512 通道                                                 │
│                                                                         │
│  conv2: Conv2d(588→512, 1×1) → BN(512) → PReLU(512)                   │
│  x: [B, 512, 7, 7]                                                     │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 4: UNet 上采样解码 (4 × Upsample)                                  │
│                                                                         │
│  每个 Upsample 模块:                                                    │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  x (来自上层) + up (来自 backbone skip)                       │     │
│  │                                                               │     │
│  │  if x.H < up.H: x = bilinear_upsample(x, scale=2)           │     │
│  │                                                               │     │
│  │  p = conv([x, up]):  BN→PReLU→Conv3×3→BN→PReLU→Conv3×3      │     │
│  │  sc = shortcut(x): Conv1×1                                   │     │
│  │  p = p + sc                                                  │     │
│  │  p2 = conv2(p): BN→PReLU→Conv3×3→BN→PReLU→Conv3×3           │     │
│  │  output = p + p2                                             │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  up_1: Upsample(512, 512+256→256)                                      │
│    input: x[B,512,7,7] + x_4[B,256,14,14]                             │
│    output: [B, 256, 14, 14]                                            │
│         ↓                                                               │
│  up_2: Upsample(256, 256+128→128)                                      │
│    input: [B,256,14,14] + x_3[B,128,28,28]                            │
│    output: [B, 128, 28, 28]                                            │
│         ↓                                                               │
│  up_3: Upsample(128, 128+64→64)                                        │
│    input: [B,128,28,28] + x_2[B,64,56,56]                             │
│    output: [B, 64, 56, 56]                                             │
│         ↓                                                               │
│  up_4: Upsample(64, 64+3→32)                                           │
│    input: [B,64,56,56] + source_img[B,3,112,112]                      │
│    注: x_1[B,64,112,112] 虽传入 forward 但 AgingModule 内部未使用，    │
│         最后一级跳连直接拼接原始 source_img（非 backbone 特征）          │
│    output: [B, 32, 112, 112]                                           │
│         ↓                                                               │
│  conv3: Conv2d(32→3, 1×1)                                              │
│    output residual: [B, 3, 112, 112]                                   │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 5: 残差合成 (Residual Image Generation)                           │
│                                                                         │
│  g_source = source_img + residual                                      │
│                                                                         │
│  设计理念: 只学习"如何改变年龄相关特征"的残差                              │
│  而不是从零生成整张图像，保留了原始图像的大量细节                          │
│                                                                         │
│  Output: g_source [B, 3, 112, 112]  ← 目标年龄的合成图像               │
└─────────────────────────────────────────────────────────────────────────┘
```

### PatchDiscriminator 结构

```
┌─────────────────────────────────────────────────────────────────────────┐
│  全局判别器 (PatchDiscriminator, repeat_num=4)  &                        │
│  局部判别器 (PatchDiscriminator, repeat_num=3)                           │
│                                                                         │
│  Input: img [B, 3, H, W] + condition (年龄组) [B]                      │
│                                                                         │
│  conv1: Conv2d(3→64, 4×4, stride=2) → LeakyReLU(0.2)                  │
│    condition_map = group2feature(condition, H/2, age_group=5)          │
│    → one-hot [B,5] → expand → [B, 5, H/2, W/2]                        │
│    concat([conv1_out, condition_map]) → [B, 69, H/2, W/2]             │
│         ↓                                                               │
│  (全局 repeat=4, 局部 repeat=3):                                        │
│  main[0]: SpectralNorm(Conv2d(69→128, 4×4, s=2)) → LeakyReLU(0.2)    │
│  main[1]: SpectralNorm(Conv2d(128→256, 4×4, s=2)) → LeakyReLU(0.2)   │
│  main[2]: SpectralNorm(Conv2d(256→512, 4×4, s=1)) → LeakyReLU(0.2)   │
│  main[3]: Conv2d(512→1, 4×4, s=1)                                     │
│         ↓                                                               │
│  Output: patch logit map [B, 1, H', W']  ← PatchGAN 输出              │
└─────────────────────────────────────────────────────────────────────────┘

  ROI 提取 (灵长类特有):  ← 针对眼睛/鼻子/口鼻区域的局部判别
  ┌───────────────────────────────────────────────────────────┐
  │  img [B,3,112,112] → 3 个局部区域 (10%边距扩充)           │
  │                                                           │
  │  ROI-1 (眼部区域):  [0.18w~0.82w, 0.18h~0.52h] → 56×56  │
  │  ROI-2 (鼻部区域):  [0.30w~0.70w, 0.36h~0.72h] → 56×56  │
  │  ROI-3 (口鼻区域):  [0.18w~0.82w, 0.50h~0.96h] → 56×56  │
  │                                                           │
  │  每个 ROI 送入 roi_discriminator (repeat_num=3)           │
  └───────────────────────────────────────────────────────────┘
```

---

## 📐 损失函数详解

### AIFR 损失

```
┌─────────────────────────────────────────────────────────────────────────┐
│  total_fr = id_loss                                                     │
│           + age_loss  × w_age   (默认 0.001，train_aifr.sh 使用 0.01)  │
│           + da_loss   × w_da    (默认 0.002，train_aifr.sh 使用 0.02)  │
│           + pk_loss   × w_pk    (w=0.10)                               │
│                                                                         │
│  ① id_loss = CrossEntropy(CosFace(embedding, label), label)            │
│     CosFace: logit = s·(cos_θ - m)  for true class                     │
│              logit = s·cos_θ         for other classes                  │
│              s=64, m=0.35                                               │
│                                                                         │
│  ② age_loss = MSE(DEX(x_age_logits), age_true)                        │
│             + CrossEntropy(x_group_logits, age2group(age_true))        │
│     DEX: Expectation over softmax distribution over 0~100 values       │
│          age_pred = Σ(i × softmax(x_age_logits)[i])  i=0..100         │
│                                                                         │
│  ③ da_loss = MSE(DEX(da_age_logits), age_true)                        │
│            + CrossEntropy(da_group_logits, age2group(age_true))        │
│     通过 GRL 反向传播，使 x_id 与年龄解耦                                │
│                                                                         │
│  ④ pk_loss = mean(ReLU(0.15 + s_neg - s_pos))                         │
│     拉近同龄不同ID的特征，提升年龄不变性                                  │
└─────────────────────────────────────────────────────────────────────────┘
```

### FAS 损失

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Discriminator 步:                                                      │
│                                                                         │
│  d_loss_global = 0.5 × (MSE(D(real, label), 1) + MSE(D(fake, label), 0)│
│  d_loss_local  = 0.5 × mean over 3 ROIs:                              │
│    MSE(roi_D(real_roi, label), 1) + MSE(roi_D(fake_roi, label), 0)    │
│  d_loss = d_loss_global + 
                                    ▼

       ┌───────────────────────────────────────────────┐
       │              两阶段训练策略                    │
       │                                               │
       │  阶段一: AIFR Only  (50,000 iter)             │
       │     └─ 仅优化 backbone + head +               │
       │         estimation_network + da_discriminator │
       │                                               │
       │  阶段二: AIFR + FAS Joint (100,000 iter)      │
       │     └─ 同时优化所有模块                        │
       │         backbone (冻结) + generator +         │
       │         discriminator + roi_discriminator     │
       └───────────────────────────────────────────────┘

                                    ▼

┌──────────────────────┐          ┌──────────────────────────────────────┐
│   AIFR 任务          │          │   FAS 任务                           │
│  (FRTaskPrimateLite) │          │  (FASTaskPrimateLite)                │
│                      │          │                                      │
│  · 人脸识别          │ 共享     │  · 年龄合成（图像生成）               │
│  · 年龄估计          │ backbone │  · 辨别真实/合成图像                  │
│  · 领域对抗          │ ◄──────► │  · 局部区域判别                      │
└──────────────────────┘          └──────────────────────────────────────┘
```

---

## 📅 训练阶段划分

```
阶段一: AIFR 单独训练
─────────────────────────────────────────────────────────────────────────
  输入: train_new.csv (灵长类数据集)
  权重初始化: mtlface_checkpoints.tar (encoder.* → backbone, strict=False)
  迭代: 50,000
  优化器: SGD (lr=0.01, momentum=0.9, weight_decay=5e-4)
  学习率调度:
    0 ~ 1000     : warmup  lr = step/1000 * 0.01
    1000 ~ 20000 : 0.01
    20000 ~ 35000: 0.001  (×0.1)
    35000 ~ 45000: 0.0001 (×0.1)
    45000 ~ 50000: 0.00001(×0.1)

阶段二: AIFR + FAS 联合训练
─────────────────────────────────────────────────────────────────────────
  输入:
    FR 分支: train_new.csv
    FAS 分支: fas_train.csv  (0~5岁 + 12岁以上占比≥80% 的个体)
  权重初始化: 阶段一最终权重 (backbone/head/estimation_network)
  迭代: 100,000
  优化器 FR: SGD (lr=0.001)
  优化器 FAS: Adam (g_lr=5e-5, d_lr=5e-5, roi_d_lr=1e-4, betas=(0.5,0.99))
```

---

## 🔄 数据流程详解

### AIFR 数据流

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. AIFR 数据加载 (MFDTrainDataset)                                      │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  CSV: train_new.csv / test_new.csv                                      │
│  字段: Photo_Name, Id, Sex, dob, Shootdate                              │
│                                                                         │
│  每条样本返回:                                                           │
│    img    ← PIL.open(path).convert('RGB')                               │
│    label  ← id_to_label[Id]  (连续整数, 0 ~ N_ids-1)                  │
│    age    ← (Shootdate - dob).days / 365.25  (float)                   │
│    gender ← Sex: 'm'→1, 'f'→0, 'unknown'→-1                           │
│                                                                         │
│  数据增强 (训练时):                                                      │
│    ┌─────────────────────────────────────────┐                         │
│    │ RandomHorizontalFlip (p=0.5)            │                         │
│    │ Resize([112, 112])                      │                         │
│    │ ToTensor                                │                         │
│    │ Normalize(mean=[0.5], std=[0.5])        │                         │
│    └─────────────────────────────────────────┘                         │
│          ↓                                                              │
│  Output: [B, 3, 112, 112]                                              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### FAS 数据流

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. FAS 数据加载 (MFDAgingDataset)                                       │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  CSV: fas_train.csv  (由 training/build_fas_dataset.py 生成)            │
│  选取规则:                                                               │
│    · 0~5岁 + 12岁以上照片 占该个体所有照片 ≥80% → FAS 训练个体          │
│    · 取其 0~5岁 和 12岁以上照片作为训练数据                              │
│    · 其余个体的 5~12岁 照片作为测试数据                                  │
│    · 保证 ID 互斥 + 时期互斥                                             │
│                                                                         │
│  按年龄组预分桶 (age_group=5, section=[3,6,9,12]):                      │
│    label_group_images[0] = 0~3岁 照片列表                               │
│    label_group_images[1] = 3~6岁 照片列表                               │
│    label_group_images[2] = 6~9岁 照片列表                               │
│    label_group_images[3] = 9~12岁 照片列表                              │
│    label_group_images[4] = 12岁以上 照片列表                            │
│                                                                         │
│  每次 __getitem__:                                                      │
│    target_label ← random.choice(non_empty_groups)                      │
│    img          ← random.choice(label_group_images[target_label])      │
│                                                                         │
│  Output: [B, 3, 112, 112], target_label [B]                            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🧠 AIFR 模块详解

### 完整 AIFR 数据流

```
输入图像 [B, 3, 112, 112]
        │
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│  AIResNetPrimateLite (Backbone, ir50)                                 │
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │  ChromaticStructuralAdapter (CSA)  ← 灵长类专用预处理模块    │     │
│  │                                                             │     │
│  │  Input: x [B, 3, 112, 112]                                 │     │
│  │                                                             │     │
│  │  rgb_branch:                                               │     │
│  │    Conv2d(3→16, 3×3) → PReLU(16)                          │     │
│  │    Conv2d(16→3, 3×3)                                       │     │
│  │                                    ╮                       │     │
│  │  shape_branch:                     │ delta = rgb + shape   │     │
│  │    gray = mean(x, dim=1)           │                       │     │
│  │    Conv2d(1→16, 3×3) → PReLU(16)  ╯                       │     │
│  │    Conv2d(16→3, 3×3)                                       │     │
│  │                                                             │     │
│  │  α (learnable scalar, init=1e-3)                           │     │
│  │  output = x + α · tanh(delta)                              │     │
│  │                                                             │     │
│  │  作用: 适配灵长类皮毛纹理/色彩特征，消除色差影响             │     │
│  │  Output: [B, 3, 112, 112]                                  │     │
│  └─────────────────────────────────────────────────────────────┘     │
│        │                                                              │
│        ▼                                                              │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │  IResNet-50 主干 (bottleneck_IR × 50层)                     │     │
│  │                                                             │     │
│  │  input_layer:                                               │     │
│  │    Conv2d(3, 64, 3×3) → BN(64) → PReLU(64)                │     │
│  │    Output x_1: [B, 64, 112, 112]                           │     │
│  │         │                                                   │     │
│  │  block1: 3 × bottleneck_IR(64→64, stride=2)               │     │
│  │    Output x_2: [B, 64, 56, 56]                             │     │
│  │         │                                                   │     │
│  │  block2: 4 × bottleneck_IR(64→128, stride=2)              │     │
│  │    Output x_3: [B, 128, 28, 28]                            │     │
│  │         │                                                   │     │
│  │  block3: 14 × bottleneck_IR(128→256, stride=2)            │     │
│  │    Output x_4: [B, 256, 14, 14]                            │     │
│  │         │                                                   │     │
│  │  block4: 3 × bottleneck_IR(256→512, stride=2)             │     │
│  │    Output x_5: [B, 512, 7, 7]                              │     │
│  │                                                             │     │
│  │  bottleneck_IR 结构:                                        │     │
│  │    BN → Conv3×3 → BN → PReLU → Conv3×3 → BN               │     │
│  │    + shortcut (MaxPool or Conv1×1+BN)                      │     │
│  └─────────────────────────────────────────────────────────────┘     │
│        │                                                              │
│        ▼   x_5: [B, 512, 7, 7]                                       │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │  Feature Separation Module (FSM / AttentionModule)          │     │
│  │                                                             │     │
│  │  Channel Attention:                                         │     │
│  │    avg_spp(x) + max_spp(x) → [B, 512×14, 1, 1]           │     │
│  │    ↓ Conv1×1(7168→448) → ReLU → Conv1×1(448→512) → Sigmoid│     │
│  │    channel_scale: [B, 512, 1, 1]                           │     │
│  │                                                             │     │
│  │  Spatial Attention:                                         │     │
│  │    [max(x,dim=1), mean(x,dim=1)] → [B, 2, 7, 7]           │     │
│  │    ↓ Conv2d(2→1, 7×7) → BN → Sigmoid                      │     │
│  │    spatial_scale: [B, 1, 7, 7]                             │     │
│  │                                                             │     │
│  │  x_age = (x·channel_scale + x·spatial_scale) × 0.5        │     │
│  │  x_id  = x - x_age                                         │     │
│  │                                                             │     │
│  │  作用: 分离身份特征(x_id)与年龄特征(x_age)                  │     │
│  │  Output:                                                    │     │
│  │    x_id:  [B, 512, 7, 7]  ← 身份相关特征                   │     │
│  │    x_age: [B, 512, 7, 7]  ← 年龄相关特征                   │     │
│  └─────────────────────────────────────────────────────────────┘     │
│        │x_id                   │x_age                                 │
│        ▼                       ▼                                      │
│  output_layer              (送入 AgeEstimationModule)                 │
│  BN(512) → Dropout →                                                 │
│  Flatten → Linear(512×7×7→512) → BN1d(512)                          │
│  Output embedding: [B, 512]                                          │
└───────────────────────────────────────────────────────────────────────┘
        │embedding [B,512]          │x_id [B,512,7,7]  │x_age [B,512,7,7]
        │                           │                  │
        ▼                           ▼                  ▼

┌────────────────────┐  ┌─────────────────────────────────────────────┐
│  CosFace Head      │  │  AgeEstimationModule                        │
│                    │  │                                             │
│  s=64, m=0.35      │  │  age_output_layer:                          │
│                    │  │    BN2d(512)                                │
│  cos_θ = emb · W   │  │    Flatten → [B, 512×7×7]                  │
│  logit = s·(cos_θ-m│  │    Linear(25088→512)                        │
│          for true  │  │    ReLU                                     │
│          s·cos_θ   │  │    Linear(512→101)  ← DEX: 0~100岁分布     │
│          for others│  │    Output x_age_logits: [B, 101]            │
│                    │  │                                             │
│  Output: [B,N_ids] │  │  group_output_layer:                        │
│                    │  │    Linear(101→5)    ← 5个年龄组             │
│  (N_ids = 训练集   │  │    Output x_group_logits: [B, 5]            │
│   个体总数)        │  │                                             │
└────────────────────┘  └─────────────────────────────────────────────┘
        │                           │
        ▼                           ▼
   id_loss                     age_loss / da_loss


┌─────────────────────────────────────────────────────────────────────────┐
│  Domain Adversarial Module (DA Discriminator)                           │
│                                                                         │
│  与 AgeEstimationModule 结构相同，但通过 GradientReverseLayer 连接       │
│                                                                         │
│  x_id [B,512,7,7] → GRL(λ=-1) → AgeEstimationModule                  │
│                                                                         │
│  目标: 让 x_id 无法预测年龄（身份特征与年龄解耦）                         │
│  GRL 在反向传播时对梯度取反，迫使 backbone 产生年龄无关的 x_id           │
│                                                                         │
│  Output: da_loss = MSE(age_pred, age_true) + CE(group_pred, group_true) │
└─────────────────────────────────────────────────────────────────────────┘


┌─────────────────────────────────────────────────────────────────────────┐
│  Pseudo-Kin Loss (PK Loss)  ← 亲缘关系伪标签对比学习                     │
│                                                                         │
│  动机: 年龄相近、物种相同、不同个体的面孔应有相似特征                      │
│                                                                         │
│  实现:                                                                   │
│    z = L2_normalize(embedding)  [B, 512]                               │
│    proxy = L2_normalize(head.weight[labels])  [B, 512]                 │
│    s_pos = Σ(z · proxy)  (正对相似度)                                   │
│                                                                         │
│    从 Memory Queue (size=4096) 中找负样本:                              │
│      条件: 不同ID + 相同性别(或未知) + 年龄组差距≤1                      │
│      取 top-K(k=5) 负样本的平均相似度 s_neg                             │
│                                                                         │
│    pk_loss = mean(ReLU(margin + s_neg - s_pos))  margin=0.15           │
│                                                                         │
│    Memory Queue 更新: 每次 all_gather 后 enqueue 当前 batch             │
└─────────────────────────────────────────────────────────────────────────┘

---

## 🎨 FAS 模块详解

### AgingModule (Generator) 完整结构

```
输入:
  source_img    [B, 3, 112, 112]   ← 源图像
  x_1           [B,  64, 112, 112] ← backbone skip connection 1
  x_2           [B,  64,  56,  56] ← backbone skip connection 2
  x_3           [B, 128,  28,  28] ← backbone skip connection 3
  x_4           [B, 256,  14,  14] ← backbone skip connection 4
  x_5           [B, 512,   7,   7] ← backbone block4 输出
  x_id          [B, 512,   7,   7] ← FSM 分离出的身份特征
  x_age         [B, 512,   7,   7] ← FSM 分离出的年龄特征 (未直接使用)
  condition     [B]                ← 目标年龄组索引 (0~4)

─────────────────────────────────────────────────────────────────────────
Step 1: 身份特征降维 + 年龄条件路由
─────────────────────────────────────────────────────────────────────────

  age_group=5, sigma=0.1, unit_count=128
  conv_dim = int((5 - 4×0.1) × 128) = 588

  conv1: Conv2d(512→588, 1×1) → BN(588) → PReLU(588)
    x_id: [B, 512, 7, 7] → [B, 588, 7, 7]
         ↓
  TaskRouter (入口路由):
    unit_mapping [5, 588]: 每个年龄组对应一段激活的通道
      组0: 通道   0~127 全激活
      组1:通道 115~242 全激活  (overlap = unit_count × sigma = 13)
      组2: 通道 230~357 全激活
      组3: 通道 345~472 全激活
      组4: 通道 460~587 全激活
    mask = unit_mapping[condition] → [B, 588, 1, 1]
    x_id = x_id × mask  ← 屏蔽与目标年龄无关的通道
    [B, 588, 7, 7]

─────────────────────────────────────────────────────────────────────────
Step 2: 年龄条件残差变换 (4 × ResidualBlock)
─────────────────────────────────────────────────────────────────────────

  每个 ResidualBlock:
  ┌─────────────────────────────────────────────────────────────────┐
  │  残差路径:                                                      │
  │    Conv2d(588→588, 3×3, pad=1) → BN                           │
  │    TaskRouter1(condition) → PReLU                              │
  │    Conv2d(588→588, 3×3, pad=1) → BN                           │
  │    TaskRouter2(condition)                                      │
  │                                                                 │
  │  主路径: shortcut = x                                          │
  │  output = PReLU(shortcut + 残差路径)                           │
  │  [B, 588, 7, 7]                                                │
  └─────────────────────────────────────────────────────────────────┘
  × 4 块串联
  最终: [B, 588, 7, 7]

─────────────────────────────────────────────────────────────────────────
Step 3: 还原到 512 通道
─────────────────────────────────────────────────────────────────────────

  conv2: Conv2d(588→512, 1×1) → BN(512) → PReLU(512)
  [B, 512, 7, 7]

─────────────────────────────────────────────────────────────────────────
Step 4: UNet 上采样解码 (4 × Upsample)
─────────────────────────────────────────────────────────────────────────

  Upsample 模块结构:
  ┌─────────────────────────────────────────────────────────────────┐
  │  if x.H < up.H: x = bilinear_upsample(x, scale=2)             │
  │  p  = conv([cat(x, up)]):  BN→PReLU→Conv3×3→BN→PReLU→Conv3×3  │
  │  sc = shortcut(x): Conv1×1(x_channels → out_channels)         │
  │  p  = p + sc                                                   │
  │  p2 = conv2(p):     BN→PReLU→Conv3×3→BN→PReLU→Conv3×3         │
  │  output = p + p2                                               │
  └─────────────────────────────────────────────────────────────────┘

  up_1: Upsample(x_ch=512, in_ch=512+256, out_ch=256)
    [B,512,7,7]  + x_4[B,256,14,14]  → [B,256,14,14]
         ↓
  up_2: Upsample(x_ch=256, in_ch=256+128, out_ch=128)
    [B,256,14,14] + x_3[B,128,28,28] → [B,128,28,28]
         ↓
  up_3: Upsample(x_ch=128, in_ch=128+64, out_ch=64)
    [B,128,28,28] + x_2[B,64,56,56]  → [B,64,56,56]
         ↓
  up_4: Upsample(x_ch=64, in_ch=64+3, out_ch=32)
    [B,64,56,56]  + source_img[B,3,112,112] → [B,32,112,112]
    注: x_1[B,64,112,112] 虽传入 AgingModule.forward 但内部未被使用，
        最后一级跳连直接拼接原始 source_img 而非 backbone 特征
         ↓
  conv3: Conv2d(32→3, 1×1)
    residual: [B, 3, 112, 112]

─────────────────────────────────────────────────────────────────────────
Step 5: 残差合成输出
─────────────────────────────────────────────────────────────────────────

  g_source = source_img + residual
  Output: [B, 3, 112, 112]  ← 目标年龄组的合成图像

  设计理念: 只学习"年龄相关的残差变化"，而非重新生成整张图
            保留原始图像中与年龄无关的身份细节
```

### PatchDiscriminator 结构

```
全局判别器 (repeat_num=4) / 局部ROI判别器 (repeat_num=3)
─────────────────────────────────────────────────────────────────────────

  Input: img [B, 3, H, W]  +  condition [B] (目标年龄组)
         ↓
  conv1: Conv2d(3→64, 4×4, stride=2) → LeakyReLU(0.2)
    输出: [B, 64, H/2, W/2]

  条件注入:
    group2feature(condition, H/2, age_group=5)
    → one-hot expand → [B, 5, H/2, W/2]
    → cat([conv1_out, cond]) → [B, 69, H/2, W/2]
         ↓
  main[0]: SN-Conv2d(69→128,  4×4, s=2) → LeakyReLU(0.2)
  main[1]: SN-Conv2d(128→256, 4×4, s=2) → LeakyReLU(0.2)
  main[2]: SN-Conv2d(256→512, 4×4, s=1) → LeakyReLU(0.2)  [全局repeat=4时额外一层]
  main[-2]:SN-Conv2d(→512,    4×4, s=1) → LeakyReLU(0.2)
  main[-1]:   Conv2d(512→1,   4×4, s=1)
         ↓
  Output: PatchGAN logit map [B, 1, H', W']

  ROI 局部区域提取 (灵长类专用 — 针对眼/鼻/口鼻):
  ┌─────────────────────────────────────────────────────┐
  │  img [B,3,112,112]  →  3 个局部 patch (各 56×56)   │
  │                                                     │
  │  ROI-1 (眼眶区域): x∈[0.18w,0.82w], y∈[0.18h,0.52h]│
  │  ROI-2 (鼻部区域): x∈[0.30w,0.70w], y∈[0.36h,0.72h]│
  │  ROI-3 (口鼻区域): x∈[0.18w,0.82w], y∈[0.50h,0.96h]│
  │  每个区域额外外扩 10% padding                        │
  │  双线性插值缩放到 56×56 或 112×112                   │
  └─────────────────────────────────────────────────────┘
```

---

## 📐 损失函数详解

### AIFR 损失汇总

```
┌─────────────────────────────────────────────────────────────────────────┐
│  total_fr_loss = id_loss                                                │
│               + age_loss × fr_age_loss_weight  (parser默认0.001, 训练脚本0.01) │
│               + da_loss  × fr_da_loss_weight   (parser默认0.002, 训练脚本0.02) │
│               + pk_loss  × pk_loss_weight      (默认 0.10)             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ① id_loss = CrossEntropy(CosFace(embedding, label), label)            │
│     CosFace margin additive: logit_i = s·(cos_θ_i - m)  [true class]  │
│                               logit_j = s· cos_θ_j       [others]      │
│     s=64, m=0.35                                                        │
│                                                                         │
│  ② age_loss = MSE(DEX_age_pred, age_true)                              │
│             + CrossEntropy(group_pred, age2group(age_true))            │
│     DEX: age_pred = Σ_i[ i × softmax(x_age_logits)_i ]  i=0..100     │
│     age2group (5组, primate):                                           │
│       [0,3)→0,  [3,6)→1,  [6,9)→2,  [9,12)→3,  [12,∞)→4             │
│                                                                         │
│  ③ da_loss = MSE(DEX(da_age_logits), age_true)                        │
│            + CrossEntropy(da_group_logits, age2group(age_true))        │
│     经 GRL 反传，梯度取反 → 强制 x_id 与年龄解耦                        │
│                                                                         │
│  ④ pk_loss = mean( ReLU(0.15 + s_neg - s_pos) )                       │
│     s_pos: 当前样本 与 CosFace proxy 的余弦相似度                       │
│     s_neg: Memory Queue 中同龄异ID top-5负样本的平均相似度              │
└─────────────────────────────────────────────────────────────────────────┘
```

### FAS 损失汇总

```
┌─────────────────────────────────────────────────────────────────────────┐
│  ── Discriminator 更新步 ──                                             │
│                                                                         │
│  d_loss_global = 0.5 × [ MSE(D(real,  label), 1)                       │
│                         + MSE(D(fake,  label), 0) ]                    │
│                                                                         │
│  d_loss_local  = mean over 3 ROIs:                                     │
│    0.5 × [ MSE(roi_D(real_roi, label), 1)                              │
│           + MSE(roi_D(fake_roi, label), 0) ]                           │
│                                                                         │
│  d_total = d_loss_global + lambda_plfd_d × d_loss_local                │
│            (lambda_plfd_d 默认 1.0)                                     │
├─────────────────────────────────────────────────────────────────────────┤
│  ── Generator 更新步 ──                                                 │
│                                                                         │
│  g_loss_global = 0.5 × MSE(D(g_source, label), 1)                      │
│                                                                         │
│  g_loss_local  = mean over 3 ROIs:                                     │
│    0.5 × MSE(roi_D(fake_roi, label), 1)                               │
│                                                                         │
│  fas_id_loss   = MSE(x_id_source, g_x_id)                              │
│    backbone(source_img).x_id  vs  backbone(g_source).x_id              │
│    强制生成图像的身份特征与源图像一致                                     │
│                                                                         │
│  fas_age_loss  = CrossEntropy(age_estimation(g_x_age)[1], target_label) │
│    生成图像的年龄组预测 与 目标年龄组 对齐                                │
│                                                                         │
│  local_id_loss = mean over 3 ROIs:                                     │
│    MSE( backbone(src_roi_112).x_id,                                    │
│         backbone(gen_roi_112).x_id )                                   │
│    局部区域身份一致性约束 (ROI 缩放到 112×112)                           │
│                                                                         │
│  total_g_loss = g_loss_global   × fas_gan_loss_weight  (parser默认75.0, 训练脚本75) │
│              + fas_id_loss      × fas_id_loss_weight   (parser默认0.002, 训练脚本0.002) │
│              + fas_age_loss     × fas_age_loss_weight  (parser默认10.0) │
│              + g_loss_local     × lambda_plfd          (parser默认10.0) │
│              + local_id_loss    × lambda_lid           (parser默认0.001) │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🔍 推理流程

### AIFR 推理（人脸识别）

```
查询图像 [1, 3, 112, 112]
        │
        ▼
  AIResNetPrimateLite.forward(x)  (return_age=False)
        │
        ├─ CSA(x)
        ├─ IResNet blocks → x_5
        ├─ FSM(x_5) → x_id, x_age
        └─ output_layer(x_id) → embedding [1, 512]
        │
        ▼
  L2_normalize(embedding) → query_feat [1, 512]
        │
        ▼
  余弦相似度对比 gallery:
    sim = query_feat @ gallery_feats.T  [1, N]
    rank-1 预测 = argmax(sim)
```

### FAS 推理（年龄合成）

```
源图像 [1, 3, 112, 112]  +  目标年龄组 condition (int 0~4)
        │
        ▼
  backbone(source_img, return_shortcuts=True)
    → x_1, x_2, x_3, x_4, x_5, x_id, x_age
        │
        ▼
  generator(source_img, x_1, x_2, x_3, x_4, x_5,
            x_id, x_age, condition=target_label)
    → g_source [1, 3, 112, 112]  ← 目标年龄合成图
```

### 5段年龄组定义（灵长类 primate）

```
┌──────┬──────────────┬──────────────────────────────────────────┐
│ 组编号│   年龄范围    │              对应生命阶段                 │
├──────┼──────────────┼──────────────────────────────────────────┤
│  0   │   0 ~ 3岁    │  幼年期 (Infant)                         │
│  1   │   3 ~ 6岁    │  少年期 (Juvenile)                       │
│  2   │   6 ~ 9岁    │  亚成年前期 (Sub-adult early)            │
│  3   │   9 ~ 12岁   │  亚成年后期 (Sub-adult late)             │
│  4   │  12岁以上     │  成年期 (Adult)                          │
└──────┴──────────────┴──────────────────────────────────────────┘

  section 边界: [3, 6, 9, 12]  (由 opt.age_group_distance 配置)
  age2group(age): 0→0, [3,6)→1, [6,9)→2, [9,12)→3, ≥12→4
```

---

## 📊 参数量统计

```
┌──────────────────────────────────────────────┬─────────────────┐
│  模块                                        │  参数量 (约)     │
├──────────────────────────────────────────────┼─────────────────┤
│  ChromaticStructuralAdapter (CSA)            │     ~3K         │
│  IResNet-50 主干                              │    ~43M         │
│  AttentionModule (FSM)                       │    ~10M         │
│  output_layer (embedding head)               │    ~13M         │
│  AgeEstimationModule                         │    ~13M         │
│  DA Discriminator                            │    ~13M         │
│  CosFace Head (N_ids 类)                     │  512×N_ids      │
├──────────────────────────────────────────────┼─────────────────┤
│  AgingModule (Generator)                     │    ~15M         │
│  PatchDiscriminator (全局)                   │     ~3M         │
│  PatchDiscriminator (局部ROI)                │     ~1M         │
└──────────────────────────────────────────────┴─────────────────┘

  Backbone (ir50) 总计: ~69M  (含 CSA + FSM + output_layer)
  FAS 模块总计:         ~19M
  全系统约:             ~88M + CosFace head
```

---

## 🔗 模块依赖关系总图

```
  aifr_primate_lite.py
  ├── AIResNetPrimateLite          (backbone)
  │   ├── ChromaticStructuralAdapter
  │   ├── IResNet (backbone.irse)
  │   ├── AttentionModule (FSM)
  │   └── output_layer
  ├── AgeEstimationModule         (age estimator / DA discriminator)
  └── backbone_dict_primate_lite  (ir34/50/64/101/irse101)

  fas_primate_lite.py
  ├── AIResNetPrimateLite          (共享 backbone, 联合训练时冻结)
  ├── AgingModule                  (generator)
  │   ├── TaskRouter
  │   ├── ResidualBlock × 4
  │   └── Upsample × 4
  └── PatchDiscriminator × 2      (global + roi)

  fr_primate_lite.py
  ├── FRTaskPrimateLite
  │   ├── backbone (AIResNetPrimateLite)
  │   ├── head (CosFace)
  │   ├── estimation_network (AgeEstimationModule)
  │   ├── da_discriminator (AgeEstimationModule + GRL)
  │   └── Memory Queue (pk_loss)
  └── FASTaskPrimateLite
      ├── generator (AgingModule)
      ├── discriminator (PatchDiscriminator)
      └── roi_discriminator (PatchDiscriminator)
```

