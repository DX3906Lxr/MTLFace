#!/usr/bin/env python
"""
MTLFace API 服务

提供两个独立端点：
  POST /api/primate/retrieve  — 灵长类面孔检索与年龄合成
                               输入: 图片
                               输出: 检索结果 + 各年龄组合成图

  POST /api/human/synthesize  — 人类面孔年龄合成
                               输入: 图片
                               输出: 30~45、45~60、60~75 岁合成图

两个端点使用不同权重：
  - 灵长类: output/joint/save_models (联合训练权重)
  - 人类:   output/finetune/{agedb|fgnet|cacd}/save_models (微调权重，默认用 agedb)
"""

from __future__ import annotations

import base64
import io
import logging
import os
import os.path as osp
import sys
import time
from typing import Dict, List, Optional

import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel
import uvicorn

# ── 项目根路径 ────────────────────────────────────────────────
_HERE = osp.dirname(osp.abspath(__file__))
_ROOT = osp.dirname(_HERE)
sys.path.insert(0, _ROOT)

from common.ops import load_network, get_dex_age, human_age2group
from common.networks import AgingModule
from primate_lite.aifr_primate_lite import (
    AgeEstimationModule, backbone_dict_primate_lite
)
from train_dataset import MFDTrainDataset
from torchvision import transforms
import torch.nn.functional as F

# ── 日志配置 ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(osp.join(_ROOT, 'api_request.log'), encoding='utf-8'),
    ],
)
logger = logging.getLogger('mtlface_api')

# ── 配置 ─────────────────────────────────────────────────────
CONFIG: Dict = {
    # 灵长类端点权重
    'primate_ckpt_dir':    osp.join(_ROOT, 'output', 'joint', 'save_models'),
    'primate_ckpt_iter':   100000,
    'primate_csv':         osp.join(_ROOT, 'dataset', 'train_new.csv'),
    'primate_image_root':  osp.join(_ROOT, '7467318'),
    # 人类端点权重（默认使用 AgeDB 微调权重；也可在运行时通过环境变量覆盖）
    'human_ckpt_dir':      os.environ.get(
        'HUMAN_CKPT_DIR',
        osp.join(_ROOT, 'output', 'finetune', 'agedb', 'save_models')
    ),
    'human_ckpt_iter':     int(os.environ.get('HUMAN_CKPT_ITER', '5000')),
    # 通用
    'age_group':           5,
    'image_size':          112,
    'output_dir':          osp.join(_ROOT, 'api_results'),
    # 人类合成目标年龄段（组索引由 age2group 决定，这里用实际年龄中点标记）
    'human_target_ages':   [37, 52, 67],   # 30~45, 45~60, 60~75 的中点
    'human_target_labels': ['30~45岁', '45~60岁', '60~75岁'],
    # 相似度
    'similarity_threshold': 0.5,
    'top_k': 10,
}


# ── 全局模型容器 ──────────────────────────────────────────────
class ModelBundle:
    """封装 backbone + estimation_network + generator。"""
    def __init__(self):
        self.backbone:            Optional[torch.nn.Module] = None
        self.estimation_network:  Optional[torch.nn.Module] = None
        self.generator:           Optional[torch.nn.Module] = None
        self.device:              torch.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.transform = transforms.Compose([
            transforms.Resize([CONFIG['image_size'], CONFIG['image_size']]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

    def load(self, ckpt_dir: str, ckpt_iter: int) -> None:
        age_group = CONFIG['age_group']
        image_size = CONFIG['image_size']

        bb = backbone_dict_primate_lite['ir50'](input_size=image_size)
        bb.load_state_dict(load_network(osp.join(ckpt_dir, f'backbone-{ckpt_iter}')))
        bb = bb.to(self.device).eval()

        en = AgeEstimationModule(input_size=image_size, age_group=age_group)
        en.load_state_dict(
            load_network(osp.join(ckpt_dir, f'estimation_network-{ckpt_iter}'))
        )
        en = en.to(self.device).eval()

        gen_path = osp.join(ckpt_dir, f'generator-{ckpt_iter}')
        gen = AgingModule(age_group=age_group)
        if osp.exists(gen_path):
            gen.load_state_dict(load_network(gen_path))
        gen = gen.to(self.device).eval()

        self.backbone           = bb
        self.estimation_network = en
        self.generator          = gen

    def is_ready(self) -> bool:
        return self.backbone is not None

    @torch.no_grad()
    def get_embedding(self, img_tensor: torch.Tensor):
        """返回 (embedding, x_id, x_age)。"""
        return self.backbone(img_tensor.to(self.device), return_age=True)

    @torch.no_grad()
    def synthesize(self, img_tensor: torch.Tensor, target_group: int) -> torch.Tensor:
        """合成指定年龄组的图像，返回 (1,3,H,W) tensor。"""
        img = img_tensor.to(self.device)
        x_1, x_2, x_3, x_4, x_5, x_id, x_age = self.backbone(
            img, return_shortcuts=True
        )
        cond = torch.tensor([target_group], device=self.device)
        synth = self.generator(img, x_1, x_2, x_3, x_4, x_5, x_id, x_age, condition=cond)
        return synth


primate_model = ModelBundle()
human_model   = ModelBundle()

# ── 数据库特征缓存（灵长类检索用）───────────────────────────
DB_FEATURES:   Optional[torch.Tensor] = None
DB_LABELS:     Optional[torch.Tensor] = None
DB_AGES:       Optional[torch.Tensor] = None
DB_GROUPS:     Optional[torch.Tensor] = None
DB_META:       Optional[list]         = None   # [{id, photo_name, age}, ...]


# ── FastAPI 应用 ──────────────────────────────────────────────
app = FastAPI(
    title="MTLFace API",
    description="灵长类面孔检索与年龄合成 + 人类面孔年龄合成",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.time()
    client = f"{request.client.host}:{request.client.port}" if request.client else "unknown"
    logger.info(
        f"▶ {request.method} {request.url.path}  "
        f"from={client}  "
        f"ct={request.headers.get('content-type', '-')}"
    )
    response = await call_next(request)
    ms = (time.time() - t0) * 1000
    logger.info(f"◀ {request.method} {request.url.path}  status={response.status_code}  {ms:.1f}ms")
    return response


# ── 辅助函数 ─────────────────────────────────────────────────
def _tensor_to_b64(t: torch.Tensor) -> str:
    """将 (1,3,H,W) tensor（值域 -1~1）转为 base64 JPEG 字符串。"""
    img_np = (t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5)
    img_np = (img_np * 255).clip(0, 255).astype('uint8')
    pil = Image.fromarray(img_np)
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=95)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def _pil_to_tensor(pil: Image.Image, bundle: ModelBundle) -> torch.Tensor:
    """PIL Image -> (1,3,H,W) tensor。"""
    return bundle.transform(pil).unsqueeze(0)


def _build_primate_db() -> None:
    """提取灵长类数据库所有图片的特征，缓存到全局变量。"""
    global DB_FEATURES, DB_LABELS, DB_AGES, DB_GROUPS, DB_META

    cache_path = osp.join(CONFIG['output_dir'], 'primate_db_cache.pt')
    if osp.exists(cache_path):
        logger.info("加载灵长类特征缓存...")
        cache = torch.load(cache_path, map_location='cpu')
        DB_FEATURES = cache['features']
        DB_LABELS   = cache['labels']
        DB_AGES     = cache['ages']
        DB_GROUPS   = cache['groups']
        DB_META     = cache['meta']
        logger.info(f"✓ 缓存加载完成，共 {len(DB_FEATURES)} 条记录")
        return

    logger.info("首次运行：提取灵长类数据库特征（可能需要几分钟）...")
    dataset = MFDTrainDataset(
        csv_path=CONFIG['primate_csv'],
        image_root=CONFIG['primate_image_root'],
        transforms=primate_model.transform,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=64, shuffle=False,
        num_workers=4, pin_memory=True
    )

    from common.ops import age2group as _age2group
    all_emb, all_lbl, all_age, all_grp, meta = [], [], [], [], []

    with torch.no_grad():
        from tqdm import tqdm
        for imgs, labels, ages, _ in tqdm(loader, desc='提取特征'):
            emb, _, _ = primate_model.backbone(
                imgs.to(primate_model.device), return_age=True
            )
            emb = F.normalize(emb, dim=1).cpu()
            grp = _age2group(ages, age_group=CONFIG['age_group'])
            all_emb.append(emb)
            all_lbl.append(labels)
            all_age.append(ages)
            all_grp.append(grp)

    DB_FEATURES = torch.cat(all_emb, 0)
    DB_LABELS   = torch.cat(all_lbl, 0)
    DB_AGES     = torch.cat(all_age, 0)
    DB_GROUPS   = torch.cat(all_grp, 0)
    DB_META     = [
        {'id': int(dataset.ids[i]),
         'photo_name': dataset.photo_names[i],
         'age': float(dataset.ages[i])}
        for i in range(len(dataset))
    ]

    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    torch.save({
        'features': DB_FEATURES, 'labels': DB_LABELS,
        'ages': DB_AGES, 'groups': DB_GROUPS, 'meta': DB_META,
    }, cache_path)
    logger.info(f"✓ 特征提取完成，共 {len(DB_FEATURES)} 条，缓存至 {cache_path}")


# ── 响应模型 ─────────────────────────────────────────────────
class RetrievalItem(BaseModel):
    id:           Optional[int]
    photo_name:   Optional[str]
    age:          Optional[float]
    group:        int
    similarity:   float
    is_placeholder: bool = False
    message:      Optional[str] = None


class PrimateResponse(BaseModel):
    query_age:         float
    query_group:       int
    retrieved_photos:  List[RetrievalItem]
    synthesized_images: List[str]   # base64，按年龄组顺序


class HumanSynthesisItem(BaseModel):
    age_range:  str            # e.g. "30~45岁"
    image_b64:  Optional[str]  # base64 JPEG，无结果时为 null


class HumanResponse(BaseModel):
    synthesized: List[HumanSynthesisItem]


class HealthResponse(BaseModel):
    status:         str
    primate_loaded: bool
    human_loaded:   bool
    gpu_available:  bool


# ── 启动事件 ─────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    # 加载灵长类模型
    p_dir  = CONFIG['primate_ckpt_dir']
    p_iter = CONFIG['primate_ckpt_iter']
    if osp.exists(osp.join(p_dir, f'backbone-{p_iter}')):
        logger.info(f"加载灵长类模型 (iter={p_iter})...")
        try:
            primate_model.load(p_dir, p_iter)
            logger.info("✓ 灵长类模型加载完成")
            _build_primate_db()
        except Exception as e:
            logger.error(f"❌ 灵长类模型加载失败: {e}")
    else:
        logger.warning(f"⚠ 灵长类权重未找到: {p_dir}/backbone-{p_iter}")

    # 加载人类模型
    h_dir  = CONFIG['human_ckpt_dir']
    h_iter = CONFIG['human_ckpt_iter']
    if osp.exists(osp.join(h_dir, f'backbone-{h_iter}')):
        logger.info(f"加载人类模型 (iter={h_iter})...")
        try:
            human_model.load(h_dir, h_iter)
            logger.info("✓ 人类模型加载完成")
        except Exception as e:
            logger.error(f"❌ 人类模型加载失败: {e}")
    else:
        logger.warning(f"⚠ 人类权重未找到: {h_dir}/backbone-{h_iter}")


# ── 路由 ─────────────────────────────────────────────────────
@app.get("/", response_model=dict)
async def root():
    return {
        "service": "MTLFace API v2",
        "endpoints": {
            "health":            "GET  /health",
            "primate_retrieve":  "POST /api/primate/retrieve",
            "human_synthesize":  "POST /api/human/synthesize",
            "docs":              "GET  /docs",
        },
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if (primate_model.is_ready() or human_model.is_ready()) else "degraded",
        primate_loaded=primate_model.is_ready(),
        human_loaded=human_model.is_ready(),
        gpu_available=torch.cuda.is_available(),
    )


@app.post("/api/primate/retrieve", response_model=PrimateResponse)
async def primate_retrieve(
    file: UploadFile = File(...),
    similarity_threshold: float = 0.5,
    top_k: int = 10,
):
    """
    灵长类面孔检索与年龄合成。
    - 输入: 灵长类面孔图片
    - 输出: 数据库中最相似的个体照片 + 各年龄组合成图
    """
    if not primate_model.is_ready():
        raise HTTPException(503, "灵长类模型未加载")
    if DB_FEATURES is None:
        raise HTTPException(503, "灵长类特征数据库未就绪")

    from common.ops import age2group as _age2group

    contents = await file.read()
    pil = Image.open(io.BytesIO(contents)).convert('RGB')
    img_t = _pil_to_tensor(pil, primate_model)

    # 提取 embedding
    with torch.no_grad():
        emb, x_id, x_age = primate_model.get_embedding(img_t)
        emb_norm = F.normalize(emb, dim=1).cpu()
        age_logits, group_logits = primate_model.estimation_network(x_age)
        query_age   = float(get_dex_age(age_logits).cpu())
        query_group = int(torch.argmax(group_logits, dim=1).cpu())

    # 检索相似个体
    sims = torch.mv(DB_FEATURES, emb_norm.squeeze(0))  # (N,)
    topk = min(top_k, len(sims))
    vals, idxs = torch.topk(sims, topk)

    retrieved = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        if v < similarity_threshold:
            continue
        m = DB_META[i]
        retrieved.append(RetrievalItem(
            id=m['id'],
            photo_name=m['photo_name'],
            age=m['age'],
            group=int(DB_GROUPS[i]),
            similarity=round(v, 4),
        ))

    # 年龄合成（每个年龄组生成一张）
    synthesized_b64 = []
    with torch.no_grad():
        for g in range(CONFIG['age_group']):
            synth = primate_model.synthesize(img_t, g)
            synthesized_b64.append(_tensor_to_b64(synth))

    return PrimateResponse(
        query_age=round(query_age, 1),
        query_group=query_group,
        retrieved_photos=retrieved,
        synthesized_images=synthesized_b64,
    )


@app.post("/api/human/synthesize", response_model=HumanResponse)
async def human_synthesize(file: UploadFile = File(...)):
    """
    人类面孔年龄合成。
    - 输入: 人类面孔图片
    - 输出: 30~45岁、45~60岁、60~75岁 三个年龄段的合成图
             若模型对应年龄组不存在（age_group 映射），则返回 null
    """
    if not human_model.is_ready():
        raise HTTPException(503, "人类模型未加载")

    import numpy as np

    contents = await file.read()
    pil = Image.open(io.BytesIO(contents)).convert('RGB')
    img_t = _pil_to_tensor(pil, human_model)

    # 三个目标年龄段直接对应 human_age2group 的组索引:
    #   组2: 30~45岁, 组3: 45~60岁, 组4: 60~75岁+
    target_groups = [2, 3, 4]
    target_labels = CONFIG['human_target_labels']  # ['30~45岁', '45~60岁', '60~75岁']
    age_group     = CONFIG['age_group']

    results: List[HumanSynthesisItem] = []
    with torch.no_grad():
        for grp, label in zip(target_groups, target_labels):
            if grp >= age_group:
                results.append(HumanSynthesisItem(age_range=label, image_b64=None))
                continue

            try:
                synth = human_model.synthesize(img_t, grp)
                results.append(HumanSynthesisItem(
                    age_range=label,
                    image_b64=_tensor_to_b64(synth),
                ))
            except Exception as e:
                logger.warning(f"合成 {label} 失败: {e}")
                results.append(HumanSynthesisItem(age_range=label, image_b64=None))

    return HumanResponse(synthesized=results)


# ── 入口 ─────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "api.server:app",
        host="0.0.0.0",
        port=int(os.environ.get('PORT', 8000)),
        log_level="info",
        reload=False,
    )

