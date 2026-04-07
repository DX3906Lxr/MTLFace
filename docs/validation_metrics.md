# validate_model_primate_lite.py 指标计算详解

> 本文档对 `validate_model_primate_lite.py` 中所有验证指标的**计算原理、代码实现、数学定义和实际意义**进行逐一详解，面向非人类灵长类跨时间面孔识别任务。

---

## 目录

1. [验证流程总览](#1-验证流程总览)
2. [模型结构与特征提取](#2-模型结构与特征提取)
3. [年龄分组机制](#3-年龄分组机制)
4. [AIFR 模块指标](#4-aifr-模块指标)
   - 4.1 [年龄估计 MAE](#41-年龄估计-mae)
   - 4.2 [年龄组分类准确率](#42-年龄组分类准确率)
   - 4.3 [类内特征相似度](#43-类内特征相似度)
   - 4.4 [跨年龄 Accuracy（Cross-Age Top-1）](#44-跨年龄-accuracycross-age-top-1)
   - 4.5 [TAR @ FAR=0.1%](#45-tar--far01)
   - 4.6 [Rank-1 识别率](#46-rank-1-识别率)
5. [FAS 模块指标](#5-fas-模块指标)
   - 5.1 [ID 保持损失（ID Loss）](#51-id-保持损失id-loss)
   - 5.2 [年龄转换准确率（Age Transfer Accuracy）](#52-年龄转换准确率age-transfer-accuracy)
6. [Probe-Gallery 构建逻辑详解](#6-probe-gallery-构建逻辑详解)
7. [指标间的关系与综合解读](#7-指标间的关系与综合解读)
8. [指标参考值与诊断指南](#8-指标参考值与诊断指南)

---

## 1. 验证流程总览

```
加载模型权重（backbone + estimation_network + generator）
        │
        ▼
加载测试数据集（CSV + 对齐图像）
        │
        ▼
  ┌─────────────────────────────┐
  │       AIFR 验证模块          │
  │  (Age-Invariant Face Recog) │
  └─────────────────────────────┘
        │  对所有图像 forward 一次 backbone
        │  收集：embedding, 真实年龄, 预测年龄,
        │        真实年龄组, 预测年龄组
        ▼
  ① 年龄估计 MAE
  ② 年龄组分类准确率（全局 + 各组）
  ③ 类内特征相似度（前50个ID）
  ④ 跨年龄 Accuracy（Cross-Age Top-1）
  ⑤ TAR @ FAR=0.1%
  ⑥ Rank-1 识别率
        │
        ▼
  ┌─────────────────────────────┐
  │       FAS 验证模块           │
  │  (Face Age Synthesis)       │
  └─────────────────────────────┘
        │  随机抽取 N 张图像
        │  对每张图生成所有年龄组的合成图
        ▼
  ⑦ ID 保持损失（MSE）
  ⑧ 年龄转换准确率
```

---

## 2. 模型结构与特征提取

### 涉及的三个子模型

| 模型 | 类名 | 权重文件 | 作用 |
|-----|-----|---------|------|
| Backbone | `AIResNetPrimateLite (IR-50)` | `backbone-{iter}` | 提取身份嵌入、身份特征、年龄特征 |
| 年龄估计网络 | `AgeEstimationModule` | `estimation_network-{iter}` | 从年龄特征预测年龄值和年龄组 |
| 生成器 | `AgingModule` | `generator-{iter}` | 合成指定年龄组的面孔图像 |

### Backbone 的三路输出

```python
# AIFR 验证时调用方式
embedding, x_id, x_age = self.backbone(images, return_age=True)
```

| 输出变量 | 含义 | 维度 | 用途 |
|---------|------|------|------|
| `embedding` | 最终身份嵌入向量 | `(B, 512)` | 计算所有识别指标 |
| `x_id` | 身份特征图（中间层） | `(B, C, H, W)` | FAS 中计算 ID 保持损失 |
| `x_age` | 年龄特征图（中间层） | `(B, C, H, W)` | 送入年龄估计网络 |

### DEX 年龄回归

`AgeEstimationModule` 输出两路：
- `x_age_pred`：形状 `(B, num_age_bins)` 的 logits，经 DEX 公式转为年龄值
- `x_group_pred`：形状 `(B, age_group)` 的 logits，经 argmax 得年龄组

**DEX（Deep EXpectation）公式：**

$$\hat{a} = \sum_{k=0}^{K-1} k \cdot \text{softmax}(p)_k$$

其中 \(K\) 为年龄离散化 bin 数，\(p\) 为网络输出 logits。这是一种软回归方式，比直接预测单一年龄值更稳定。代码实现：

```python
# common/ops.py
def get_dex_age(pred):
    pred = F.softmax(pred, dim=1)
    value = torch.sum(
        pred * torch.arange(pred.size(1)).to(pred.device),
        dim=1
    )
    return value
```

---

## 3. 年龄分组机制

### 灵长类年龄分组（`age2group`，默认）

`age_group=5` 时的分组规则（专为本项目灵长类数据集设计，适配 0–22 岁跨度）：

| 组别 | 年龄范围 | 含义 |
|-----|---------|------|
| 组 0 | 0 ~ 3 岁 | 幼年期 |
| 组 1 | 3 ~ 6 岁 | 少年早期 |
| 组 2 | 6 ~ 9 岁 | 少年中期 |
| 组 3 | 9 ~ 12 岁 | 少年晚期 |
| 组 4 | 12 岁以上 | 成年期 |

```python
# common/ops.py
def age2group(age, age_group):
    # age_group=5 时：
    section = [3, 6, 9, 12]
    for i, thresh in enumerate(section, 1):
        groups[age > thresh] = i
    return groups
```

> **为什么用年龄组而非精确年龄？**
> 灵长类个体出生日期常为估计值（`dob_estimated=True`），误差可达数月至数年（`error_dob` 字段）。用分组（每组 3 岁跨度）可容纳这种不确定性，避免因年龄误差导致错误的正/负样本对划分。

### 人类年龄分组（`human_age2group`，可选）

启用 `--use_human_age_group` 时使用，专为 AgeDB/FGNET/CACD 等人类数据集设计（每组约 15 岁跨度），与灵长类分组互斥。

---

## 4. AIFR 模块指标

`validate_aifr()` 方法首先对测试集所有图像做一次完整 forward，收集全部嵌入和标签，再逐一计算下列指标。

### 4.1 年龄估计 MAE

#### 数学定义

$$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |\hat{a}_i - a_i|$$

其中 \(\hat{a}_i\) 为网络预测年龄，\(a_i\) 为 CSV 中的真实年龄（`Shootdate - dob` 计算得到）。

#### 代码实现

```python
age_mae = torch.abs(all_ages_pred - all_ages_true).mean().item()
```

#### 意义与解读

- **衡量年龄估计模块的绝对精度**，单位为岁
- 对于灵长类，由于 `dob` 本身有估计误差（`error_dob` 字段，部分个体误差达 182 天≈0.5 岁），MAE < 1.0 岁可视为优秀
- MAE 过大说明 `AgeEstimationModule` 未能从年龄特征 `x_age` 中学到有效的年龄表示
- MAE 与跨年龄识别性能间接相关：年龄估计越准确，年龄组划分越正确，跨年龄对的构建越可靠

#### 诊断

| MAE 范围 | 评价 |
|---------|------|
| < 1.0 岁 | 优秀 |
| 1.0 ~ 2.0 岁 | 良好 |
| 2.0 ~ 3.5 岁 | 一般（接近一个年龄组宽度）|
| > 3.5 岁 | 较差，超过单个年龄组范围 |

---

### 4.2 年龄组分类准确率

#### 数学定义

$$\text{GroupAcc} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}[\hat{g}_i = g_i]$$

其中 \(\hat{g}_i = \arg\max(\text{x\_group\_pred}_i)\)，\(g_i = \text{age2group}(a_i)\)。

#### 代码实现

```python
group_pred = torch.argmax(x_group_pred, dim=1)          # 预测年龄组
group_true = self._age2group_fn(ages, age_group=self.age_group)  # 真实年龄组
group_acc = (all_groups_pred == all_groups_true).float().mean().item()

# 各组分项统计
for i in range(self.age_group):
    mask = all_groups_true == i
    grp_acc = (all_groups_pred[mask] == all_groups_true[mask]).float().mean().item()
```

#### 意义与解读

- **衡量模型是否能正确区分不同年龄段**
- 年龄组分类是 MTLFace 多任务学习的核心辅助任务，分类准确率越高，说明 `x_age` 特征承载了足够的年龄语义信息
- 各组分项准确率揭示了模型在不同生命阶段的能力差异：
  - 若组 0（幼年）准确率低，说明幼年面孔特征不稳定，模型难以区分
  - 若相邻组（如组 1 vs 组 2）混淆严重，可考虑合并年龄组或增加边界样本
- **该指标与跨年龄识别直接相关**：年龄组分类错误会导致同年龄段的图像被误判为跨年龄，污染正/负样本对

---

### 4.3 类内特征相似度

#### 数学定义

对同一身份 \(c\)，设其所有图像的归一化嵌入为 \(\{\mathbf{e}_i\}\)，类内相似度定义为：

$$\text{IntraSim}_c = \frac{1}{|P_c|} \sum_{(i,j) \in P_c} \mathbf{e}_i^\top \mathbf{e}_j$$

其中 \(P_c\) 为该身份所有图像对的上三角集合，\(\mathbf{e}_i = \frac{\text{emb}_i}{\|\text{emb}_i\|}\)。

#### 代码实现

```python
# 只计算前 50 个身份（加速）
for label in unique_labels[:50]:
    mask = all_labels == label
    if mask.sum() > 1:
        embeddings_sub = all_embeddings[mask]
        embeddings_norm = F.normalize(embeddings_sub, dim=1)
        sim_matrix = torch.mm(embeddings_norm, embeddings_norm.t())  # 余弦相似度矩阵
        # 只取上三角（避免自相似和重复计数）
        sim_values = sim_matrix[
            torch.triu(torch.ones_like(sim_matrix), diagonal=1) == 1
        ]
        intra_class_sims.extend(sim_values.tolist())
```

#### 意义与解读

- **衡量同一个体在不同时间点拍摄的照片在特征空间中的聚集程度**
- 理想情况下，同一个体的所有图像（无论年龄）应映射到特征空间的相近位置，即类内相似度趋近 1.0
- 实际中，跨年龄面孔的类内相似度往往低于同年龄面孔，此指标的高低直接反映模型的年龄不变性
- 输出格式：`均值 ± 标准差`，标准差大说明个体内部差异悬殊（部分年龄段图像偏离）

| 类内相似度 | 解读 |
|----------|------|
| \u003e 0.7 | 优秀，年龄不变性强 |
| 0.5 ~ 0.7 | 良好 |
| 0.3 ~ 0.5 | 一般，跨年龄差异明显 |
| \u003c 0.3 | 较差，模型未能消除年龄变化 |

---

### 4.4 跨年龄 Accuracy（Cross-Age Top-1）

这是本项目最核心的识别指标，由 `compute_accuracy()` 函数实现。

#### 任务定义

**跨年龄封闭集检索（Cross-Age Closed-Set Retrieval）**：

- 对于每个 probe 图像（来自某一年龄组），在 gallery 中找最相似的图像
- **强制要求**：匹配必须来自**不同年龄组**，即验证模型是否能跨时间识别同一个体
- 只统计有跨年龄样本的个体（`unique_grps ≥ 2`）

#### 数学定义

$$\text{Accuracy} = \frac{\sum_{i \in \text{Probe}} \mathbb{1}[\text{label}(\arg\max_{j: g_j \neq g_i} \cos(\mathbf{e}_i, \mathbf{e}_j)) = \text{label}(i)]}{|\text{Probe}|}$$

#### Probe-Gallery 构建（`_build_probe_gallery`）

```python
for uid in labels.unique():             # 遍历每个个体
    uid_idx = ...                        # 该个体所有图像的索引
    unique_grps = uid_groups.unique()    # 该个体涉及的年龄组
    if len(unique_grps) < 2:
        continue                          # 只有一个年龄组的个体跳过
    for grp in unique_grps:
        grp_idx = ...                    # 该个体在该年龄组的所有图像
        probe_set.add(rng.choice(grp_idx))  # 每个 (个体, 年龄组) 随机选一张作 probe
```

**设计要点：**
- 每个 `(个体 ID, 年龄组)` 组合贡献**恰好一张** probe 图像
- 未被选为 probe 的图像全部进入 gallery
- 若某个体只有一个年龄组的图像，该个体**完全不参与**指标计算

#### 检索过程

```python
for pi in probe_indices:
    probe_grp = age_groups_long[pi].item()
    diff_age = (groups_gallery != probe_grp)  # gallery 中与 probe 年龄组不同的图像
    if diff_age.sum() == 0:
        continue                               # 没有跨年龄 gallery，跳过
    sim = torch.mv(emb_gallery, emb_norm[pi]) # 计算余弦相似度
    sim[~diff_age] = -2.0                      # 屏蔽同年龄组的 gallery（强制跨年龄）
    top1 = sim.argmax().item()                 # 取最相似的跨年龄 gallery 图像
    if labels_gallery[top1] == labels[pi]:     # 身份正确则计 correct
        correct += 1
```

#### 意义与解读

- **这是衡量跨时间面孔识别能力的最直接指标**
- 与普通 Top-1 accuracy 的关键区别：**强制跨年龄匹配**，不允许用同年龄段的图像作答案
- `valid queries`：参与计算的有效 probe 数量，反映测试集中有多少个体有跨年龄样本
- 随机种子固定（`seed=42`），保证结果可复现

| Accuracy | 评价（参考灵长类识别难度） |
|---------|-------------------------|
| \u003e 80% | 优秀 |
| 60% ~ 80% | 良好 |
| 40% ~ 60% | 一般 |
| \u003c 40% | 较差，接近随机水平 |

---

### 4.5 TAR @ FAR=0.1%

由 `compute_tar_at_far()` 函数实现，是**验证（Verification）**任务的核心指标。

#### 任务定义

**跨年龄面孔验证（Cross-Age Face Verification）**：
给定一对图像，判断是否属于同一个体，且要求两张图来自**不同年龄组**。

#### 数学定义

$$\text{TAR} = \frac{\text{正确接受的正对数}}{\text{总正对数}} \quad \text{at} \quad \text{FAR} = \frac{\text{错误接受的负对数}}{\text{总负对数}} = 0.001$$

即：在误接受率仅为 0.1% 的严格阈值下，模型能正确识别多少比例的跨年龄同一身份对。

#### 代码实现（详解）

**第一步：构建跨年龄正对（Positive Pairs）**

```python
for uid in unique_ids:
    idx = np.where(labels_np == uid)[0]     # 该个体所有图像索引
    for ii, jj in combinations(idx, 2):
        # 只取年龄组不同的图像对
        if age_groups_np[idx[ii]] != age_groups_np[idx[jj]]:
            pos_pairs.append((idx[ii], idx[jj]))
# 若正对超过 200000，随机下采样
if len(pos_pairs) \u003e 200000:
    pos_pairs = pos_pairs[rng.choice(len(pos_pairs), 200000, replace=False)]
```

**第二步：构建跨年龄负对（Negative Pairs）**

```python
# 负对数量 = min(200000, 正对数×10)，保证正负比约 1:10
num_neg = min(200000, len(pos_scores) * 10)
while len(neg_scores) \u003c num_neg:
    i, j = rng.integers(0, N, size=2)
    # 条件：不同个体 AND 不同年龄组
    if labels_np[i] != labels_np[j] and age_groups_np[i] != age_groups_np[j]:
        neg_scores.append(dot(emb_norm[i], emb_norm[j]))
```

**第三步：确定阈值并计算 TAR**

```python
# 按分数从高到低排序负对
neg_sorted = np.sort(neg_scores)[::-1]
# FAR=0.001 对应的阈值：只允许 0.1% 的负对得分超过该阈值
threshold_idx = int(np.ceil(far_threshold * len(neg_sorted))) - 1
threshold = neg_sorted[threshold_idx]
# TAR：正对中有多少超过该阈值
TAR = np.mean(np.array(pos_scores) \u003e= threshold)
```

#### 图示说明

```
负对得分分布（从高到低排序）：

  [高分] ───────────────────[threshold]─────[低分]
                                ↑
                         FAR=0.1% 位置
                     （只有 0.1% 的负对在此以上）

正对得分中，有多少落在 threshold 右侧（高分区）= TAR
```

#### 意义与解读

- **TAR@FAR=0.1% 是人脸识别领域的工业标准安全指标**，模拟真实部署中极低误报率下的召回能力
- FAR=0.1% 意味着每 1000 次验证中最多允许 1 次误报，非常严格
- 正负对均强制跨年龄，排除同年龄段的"容易对"，真实反映模型的跨时间泛化能力
- 该指标对阈值非常敏感，嵌入质量稍差会导致显著下降

| TAR@FAR=0.1% | 评价 |
|-------------|------|
| \u003e 70% | 优秀 |
| 50% ~ 70% | 良好 |
| 30% ~ 50% | 一般 |
| \u003c 30% | 较差 |

\u003e **注意**：若测试集中跨年龄正对数量不足，该指标返回 `N/A`。这通常意味着测试集中大多数个体只有单一年龄段的照片，需扩充测试集。

---

### 4.6 Rank-1 识别率

#### 代码实现

```python
def compute_rank1(embeddings, labels, age_groups):
    return compute_accuracy(embeddings, labels, age_groups)
```

`compute_rank1` **与 `compute_accuracy` 使用完全相同的函数**，两者计算结果相同，在验证报告中打印两次是为了语义区分：

- **Accuracy**：强调封闭集分类准确率（给定 probe，gallery 中必有正确答案）
- **Rank-1**：强调开放集检索中最高排名的命中率

在本脚本的实现中，两者数值完全一致，均表示：**跨年龄 Top-1 命中率**。

#### 与标准 Rank-1 的区别

标准 CMC（Cumulative Match Characteristic）Rank-1 不限制年龄组，而本实现：
1. Gallery 中同年龄组的候选得分被强制设为 `-2.0`（屏蔽）
2. 只统计至少有两个年龄组样本的个体

这使得 Rank-1 专门衡量**跨年龄检索能力**，而非一般的人脸识别能力。

---

## 5. FAS 模块指标

`validate_fas()` 方法验证生成器（`AgingModule`）的面孔年龄合成质量。对随机抽取的 N 张原始图像，逐一合成所有年龄组的目标图像，然后评估合成质量。

### 5.1 ID 保持损失（ID Loss）

#### 数学定义

$$\mathcal{L}_{\text{ID}} = \frac{1}{N \cdot G} \sum_{i=1}^{N} \sum_{g=0}^{G-1} \| \mathbf{x}_{\text{id}}^{(i)} - \mathbf{x}_{\text{id}}^{(i,g)} \|_2^2$$

其中：
- \(\mathbf{x}_{\text{id}}^{(i)}\)：原始图像通过 backbone 提取的身份特征图
- \(\mathbf{x}_{\text{id}}^{(i,g)}\)：合成为年龄组 \(g\) 的图像再过 backbone 提取的身份特征图
- \(G\)：年龄组数量（默认 5）

#### 代码实现

```python
for target_group in range(self.age_group):
    cond = torch.tensor([target_group]).to(self.device)
    # 生成目标年龄组的合成图像
    synth = self.generator(
        img, x_1, x_2, x_3, x_4, x_5,
        x_id_orig, x_age_orig, condition=cond
    )
    # 合成图像重新过 backbone 提取身份特征
    _, x_id_synth, x_age_synth = self.backbone(synth, return_age=True)
    # 计算身份特征的 MSE
    id_losses.append(F.mse_loss(x_id_orig, x_id_synth).item())
```

#### 意义与解读

- **衡量年龄合成时身份信息的保留程度**
- ID Loss 越低，说明生成器在改变面孔年龄外观时，保留了原始个体的身份特征
- 该损失在**特征空间**（而非像素空间）计算，比像素级 MSE 更能反映语义层面的身份一致性
- 输出格式：`均值 ± 标准差`，标准差反映合成质量在不同个体/年龄组间的稳定性

| ID Loss | 评价 |
|--------|------|
| \u003c 0.05 | 优秀，身份保持极好 |
| 0.05 ~ 0.15 | 良好 |
| 0.15 ~ 0.30 | 一般，部分身份信息丢失 |
| \u003e 0.30 | 较差，合成图像身份漂移严重 |

### 5.2 年龄转换准确率（Age Transfer Accuracy）

#### 数学定义

$$\text{AgeTransAcc} = \frac{1}{N \cdot G} \sum_{i=1}^{N} \sum_{g=0}^{G-1} \mathbb{1}[\arg\max(\hat{p}_{\text{group}}^{(i,g)}) = g]$$

其中 \(\hat{p}_{\text{group}}^{(i,g)}\) 为合成图像经年龄估计网络输出的年龄组概率。

#### 代码实现

```python
# 合成图像经年龄估计网络预测年龄组
_, x_group_synth = self.estimation_network(x_age_synth)
# 预测年龄组是否等于目标年龄组
age_accs.append(
    torch.argmax(x_group_synth, 1).item() == target_group
)
```

#### 意义与解读

- **衡量生成器是否真正改变了面孔的年龄外观**（而非仅复制原图）
- 用年龄估计网络评估合成图像，形成一个自一致性环路：生成器生成的图像应被年龄估计网络正确分类到目标年龄组
- 高年龄转换准确率 + 低 ID Loss 是最理想状态：改变了年龄外观，同时保留了身份
- 若准确率低，说明生成器的条件控制（`condition`）不够有效，合成图像无法被感知为目标年龄

| 年龄转换准确率 | 评价 |
|-------------|------|
| \u003e 85% | 优秀 |
| 70% ~ 85% | 良好 |
| 50% ~ 70% | 一般 |
| \u003c 50% | 较差，几乎无法控制年龄 |

---

## 6. Probe-Gallery 构建逻辑详解

`_build_probe_gallery()` 是整个 AIFR 验证的基础，其设计决策直接影响 Accuracy 和 Rank-1 的计算。

### 构建规则图示

假设数据集有 3 个个体，分布如下：

```
个体 A（ID=1）：
  年龄组0：图像 [0, 1, 2]
  年龄组1：图像 [3, 4]
  年龄组2：图像 [5]

个体 B（ID=2）：
  年龄组0：图像 [6, 7]
  （只有一个年龄组，不参与）

个体 C（ID=3）：
  年龄组1：图像 [8]
  年龄组3：图像 [9, 10]
```

**Probe 选取（每个 [个体, 年龄组] 随机选1张）：**

```
个体 A, 组0 → probe: 图像1（示例）
个体 A, 组1 → probe: 图像3（示例）
个体 A, 组2 → probe: 图像5
个体 C, 组1 → probe: 图像8
个体 C, 组3 → probe: 图像9（示例）

Probe 集合：{1, 3, 5, 8, 9}
```

**Gallery：所有不在 probe 集合中的图像**
```
Gallery：{0, 2, 4, 6, 7, 10}  （含个体 B 的图像，作为干扰项）
```

**检索时的年龄约束：**
```
probe 图像1（个体A, 组0）→ 只能匹配 gallery 中组≠0 的图像
    候选：{4（个体A,组1）, 10（个体C,组3）}
    屏蔽：{0, 2（个体A,组0）, 6, 7（个体B,组0）}
    正确答案：4
```

### 关键设计决策

| 决策 | 原因 |
|-----|------|
| 每组只选一张 probe | 避免同年龄组内的图像互相成为答案，保证跨年龄匹配 |
| 只有≥2个年龄组的个体参与 | 保证每个 probe 至少有一个跨年龄的正确 gallery 图像 |
| Gallery 包含所有个体（含无跨年龄个体）| 增加检索难度，模拟真实开放集场景 |
| 随机种子固定（seed=42）| 保证结果可复现，probe 选取不影响对比实验 |

---

## 7. 指标间的关系与综合解读

### 指标依赖关系图

```
年龄估计 MAE ──┐
               ├──→ 年龄组分类准确率 ──→ 跨年龄对构建质量
年龄组分类 ────┘                              │
                                             ▼
类内特征相似度 ←──── embedding 质量 ──→ Cross-Age Accuracy
                                      ├──→ TAR@FAR=0.1%
                                      └──→ Rank-1

ID Loss ────────────────────────────→ FAS 质量
年龄转换准确率 ──────────────────────→ FAS 质量
```

### 典型结果模式分析

**模式一：Accuracy 高但 TAR@FAR=0.1% 低**
- 含义：模型能找到正确答案（检索能力强），但正负对的分数分布重叠严重（验证能力弱）
- 原因：特征嵌入的边界不清晰，类间距离不够大
- 建议：加强 margin loss（如 ArcFace margin 增大）

**模式二：年龄组分类高但 Cross-Age Accuracy 低**
- 含义：模型能判断年龄，但不能跨年龄识别身份
- 原因：多任务学习中年龄分支主导，身份分支被压制
- 建议：调整 AIFR 损失权重，增大身份损失比例

**模式三：ID Loss 低但年龄转换准确率低**
- 含义：生成器保留了身份（好），但没有改变年龄外观（差）
- 原因：生成器倾向于复制原图，年龄条件控制失效
- 建议：增大年龄条件损失权重，检查 condition 注入方式

**模式四：MAE 高但 Cross-Age Accuracy 可接受**
- 含义：年龄预测不准但识别还行
- 原因：年龄组划分本身较宽松（每组3岁），MAE 在组内范围内不影响分组
- 解读：可接受，但若 MAE 超过3岁（超过一个组宽度）则需要关注

---

## 8. 指标参考值与诊断指南

### 汇总表

| 指标 | 计算位置 | 单位 | 优秀 | 良好 | 较差 | N/A 原因 |
|-----|---------|------|------|------|------|----------|
| 年龄估计 MAE | `validate_aifr` | 岁 | <1.0 | 1~2 | >3.5 | — |
| 年龄组分类准确率 | `validate_aifr` | % | >90% | 75~90% | <60% | — |
| 类内特征相似度 | `validate_aifr` | 余弦值 | >0.7 | 0.5~0.7 | <0.3 | 所有身份仅1张图 |
| Cross-Age Accuracy | `compute_accuracy` | % | >80% | 60~80% | <40% | 无跨年龄样本 |
| TAR@FAR=0.1% | `compute_tar_at_far` | % | >70% | 50~70% | <30% | 跨年龄正对不足 |
| Rank-1 | `compute_rank1` | % | >80% | 60~80% | <40% | 无跨年龄样本 |
| ID 保持损失 | `validate_fas` | MSE | <0.05 | 0.05~0.15 | >0.30 | num_fas_samples=0 |
| 年龄转换准确率 | `validate_fas` | % | >85% | 70~85% | <50% | num_fas_samples=0 |

### 常见问题诊断

**Q: Cross-Age Accuracy 和 Rank-1 都显示 N/A**
- 原因：测试集中所有个体都只有一个年龄组的图像，`_build_probe_gallery` 没有选出任何 probe
- 解决：检查 `test_new.csv` 中个体是否跨多个拍摄日期，确认 `age2group` 分组是否合理（可能所有图像落在同一组）

**Q: TAR@FAR=0.1% 显示 N/A**
- 原因：`compute_tar_at_far` 中未能构建足够的跨年龄正对或负对
- 解决：扩大测试集，或降低 `far_threshold`（如改为 0.01）

**Q: 各年龄组准确率差异极大**
- 原因：数据不均衡，某些年龄组样本极少
- 解决：检查各组样本量，在训练时使用加权采样

**Q: ID Loss 很低但识别指标也很低**
- 原因：生成器和 backbone 共享权重，生成器过拟合到恒等变换
- 解决：检查生成器是否正确训练，增大年龄条件损失权重

### 运行验证脚本

```bash
# 标准验证（灵长类数据集）
python validate_model_primate_lite.py \
    --checkpoint_dir  ./output/joint/save_models \
    --checkpoint_iter 100000 \
    --csv_path        ./dataset/test_new.csv \
    --image_root      ./7467318/Images_aligned \
    --age_group       5 \
    --num_fas_samples 100

# 跳过 FAS 验证（只测识别指标，更快）
python validate_model_primate_lite.py \
    --checkpoint_dir  ./output/joint/save_models \
    --checkpoint_iter 100000 \
    --csv_path        ./dataset/test_new.csv \
    --image_root      ./7467318/Images_aligned \
    --age_group       5 \
    --num_fas_samples 0

# 人类数据集验证（CACD/AgeDB）
python validate_model_primate_lite.py \
    --checkpoint_dir  ./output/joint/save_models \
    --checkpoint_iter 100000 \
    --csv_path        ./dataset/cross_age_test.csv \
    --image_root      ./dataset/Images \
    --age_group       5 \
    --use_human_age_group
```

验证结果自动保存至 `{checkpoint_dir}/validation_results.txt`。

---

## 附录：指标计算流程时序图

```
validate_aifr()
│
├─ [DataLoader 循环] 对每个 batch:
│     backbone(images, return_age=True)
│     → embedding (512-d)
│     → x_age → estimation_network → age_pred, group_pred
│     → 收集到 all_embeddings, all_labels, all_ages_*, all_groups_*
│
├─ age_mae    = |age_pred - age_true|.mean()
├─ group_acc  = (group_pred == group_true).mean()
│
├─ [类内相似度] 前50个身份的归一化嵌入两两余弦相似度
│
├─ compute_accuracy(embeddings, labels, age_groups)
│     _build_probe_gallery() → probe_indices, gallery_mask
│     [probe 循环]
│       sim = emb_gallery @ emb_probe  (余弦相似度)
│       sim[同年龄组] = -2.0           (屏蔽)
│       top1 = argmax(sim)
│       correct += (label[top1] == label[probe])
│     → accuracy = correct / len(probe_indices)
│
├─ compute_tar_at_far(embeddings, labels, age_groups)
│     构建跨年龄正对 pos_pairs
│     构建跨年龄负对 neg_scores (随机采样)
│     threshold = neg_sorted[FAR*len(neg) - 1]
│     → TAR = mean(pos_scores >= threshold)
│
validate_fas()
│
├─ [随机抽样 N 张图像]
│     backbone(img, return_shortcuts=True)
│     → x_1..x_5 (skip connections), x_id_orig, x_age_orig
│
├─ [目标年龄组循环 g in range(age_group)]
│     synth = generator(img, x_1..5, x_id, x_age, condition=g)
│     _, x_id_synth, x_age_synth = backbone(synth, return_age=True)
│     id_loss = MSE(x_id_orig, x_id_synth)
│     age_acc = (argmax(estimation_network(x_age_synth)) == g)
│
└─ 输出: id_loss_mean ± std, age_transfer_accuracy
```
 
