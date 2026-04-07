"""
CSV格式数据集加载器 + PrimateFace预处理
用于非人类跨时间面孔识别数据集
方案A: 使用PrimateFace检测+关键点提取进行对齐
"""
import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import cv2
import warnings

# PrimateFace imports
try:
    from mmdet.apis import inference_detector, init_detector
    from mmpose.apis import inference_topdown, init_model as init_pose_estimator
    from mmpose.evaluation.functional import nms
    from mmpose.structures import merge_data_samples
    from mmpose.utils import adapt_mmdet_pipeline
    PRIMATEFACE_AVAILABLE = True
except ImportError:
    PRIMATEFACE_AVAILABLE = False
    warnings.warn("MMDetection/MMPose not available. PrimateFace preprocessing disabled.")


class PrimateFaceAligner:
    """PrimateFace检测器和对齐器"""
    
    def __init__(
        self,
        det_config,
        det_checkpoint,
        pose_config,
        pose_checkpoint,
        device='cuda:0',
        bbox_thr=0.5,
        kpt_thr=0.6,
        nms_thr=0.5,
        use_5_points=True,
        point_scheme='A-2'  # 'A-1' (ArcFace风格) 或 'A-2' (上半脸优先)
    ):
        """
        初始化PrimateFace对齐器
        
        参数:
            det_config: 检测模型配置文件路径
            det_checkpoint: 检测模型权重路径
            pose_config: 关键点模型配置文件路径
            pose_checkpoint: 关键点模型权重路径
            device: 设备
            bbox_thr: 检测阈值
            kpt_thr: 关键点置信度阈值
            nms_thr: NMS阈值
            use_5_points: 是否使用5点对齐（否则只用bbox）
            point_scheme: 5点方案 ('A-1' 或 'A-2')
        """
        if not PRIMATEFACE_AVAILABLE:
            raise ImportError("MMDetection/MMPose required for PrimateFace preprocessing")
        
        self.device = device
        self.bbox_thr = bbox_thr
        self.kpt_thr = kpt_thr
        self.nms_thr = nms_thr
        self.use_5_points = use_5_points
        self.point_scheme = point_scheme
        
        # 初始化检测模型
        self.det_model = init_detector(
            det_config,
            det_checkpoint,
            device=device,
            cfg_options=dict(model=dict(test_cfg=dict(score_thr=0.01)))
        )
        self.det_model.cfg = adapt_mmdet_pipeline(self.det_model.cfg)
        
        # 初始化关键点模型
        self.pose_model = init_pose_estimator(
            pose_config,
            pose_checkpoint,
            device=device,
            cfg_options=dict(model=dict(test_cfg=dict(output_heatmaps=False)))
        )
        
        # 定义5点方案
        # 重要发现: PrimateFace使用"图像视角"，而ArcFace模板使用"人物视角"
        # PrimateFace: 36-41=图像左侧眼睛, 42-47=图像右侧眼睛
        # ArcFace模板: 左眼=人物左眼(图像右侧), 右眼=人物右眼(图像左侧)
        # 因此需要交换: left_eye用42-47(图像右侧), right_eye用36-41(图像左侧)
        if point_scheme == 'A-1':
            # 方案A-1: ArcFace风格 (含嘴角)
            self.keypoint_indices = {
                'left_eye': list(range(42, 48)),  # 人物左眼 = 图像右侧 = PrimateFace的42-47
                'right_eye': list(range(36, 42)),  # 人物右眼 = 图像左侧 = PrimateFace的36-41
                'nose': [33],
                'left_mouth': [54],  # 交换！人物左嘴角 = 图像右侧 = PrimateFace的54
                'right_mouth': [48]  # 交换！人物右嘴角 = 图像左侧 = PrimateFace的48
            }
        else:  # A-2
            # 方案A-2: 上半脸优先
            self.keypoint_indices = {
                'left_eye': list(range(42, 48)),  # 人物左眼 = 图像右侧 = PrimateFace的42-47
                'right_eye': list(range(36, 42)),  # 人物右眼 = 图像左侧 = PrimateFace的36-41
                'nose_bridge': list(range(27, 31)),  # 取中点
                'left_nose': [35],  # 交换！人物左鼻翼 = 图像右侧 = PrimateFace的35
                'right_nose': [31]  # 交换！人物右鼻翼 = 图像左侧 = PrimateFace的31
            }
    
    def detect_and_align(self, image):
        """
        检测面孔并提取对齐后的112x112图像
        
        参数:
            image: PIL Image或numpy array (RGB)
        
        返回:
            aligned_face: 对齐后的112x112 numpy array (RGB)
            success: 是否成功检测和对齐
        """
        # 转换为numpy array (BGR for OpenCV)
        if isinstance(image, Image.Image):
            img_np = np.array(image)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = image if len(image.shape) == 3 and image.shape[2] == 3 else image
        
        # 1. 检测面孔
        det_result = inference_detector(self.det_model, img_bgr)
        pred_instances = det_result.pred_instances.cpu().numpy()
        
        bboxes = pred_instances.bboxes
        scores = pred_instances.scores
        labels = pred_instances.labels
        
        # 过滤: 只保留类别0 (primate face) 且分数>阈值
        keep_idxs = np.logical_and(labels == 0, scores > self.bbox_thr)
        bboxes = bboxes[keep_idxs]
        scores = scores[keep_idxs]
        
        # NMS
        if len(bboxes) > 0:
            bboxes_xyxy = np.column_stack([bboxes[:, 0], bboxes[:, 1], 
                                           bboxes[:, 2], bboxes[:, 3], scores])
            keep_idxs = nms(bboxes_xyxy, self.nms_thr)
            bboxes = bboxes[keep_idxs]
            scores = scores[keep_idxs]
        
        # 如果没有检测到面孔，返回失败
        if len(bboxes) == 0:
            print(f"[Debug] Branch: Fallback (No face detected)")
            # Fallback: 直接crop中心区域
            h, w = img_bgr.shape[:2]
            size = min(h, w)
            y1 = (h - size) // 2
            x1 = (w - size) // 2
            cropped = img_bgr[y1:y1+size, x1:x1+size]
            resized = cv2.resize(cropped, (112, 112))
            resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            return resized_rgb, False
        
        # 取置信度最高的bbox
        best_idx = np.argmax(scores)
        bbox = bboxes[best_idx]
        
        # 2. 如果使用5点对齐，提取关键点
        if self.use_5_points:
            # 提取关键点
            pose_results = inference_topdown(self.pose_model, img_bgr, [bbox], bbox_format='xyxy')
            merged_results = merge_data_samples(pose_results)
            
            if len(merged_results.pred_instances) > 0:
                keypoints = merged_results.pred_instances.keypoints[0]  # (68, 2)
                keypoint_scores = merged_results.pred_instances.keypoint_scores[0]  # (68,)
                
                # 提取5个关键点
                landmarks_5 = self._extract_5_points(keypoints, keypoint_scores)
                
                # 检查关键点平均置信度
                avg_confidence = np.mean([keypoint_scores[idx].mean() 
                                         for indices in self.keypoint_indices.values() 
                                         for idx in indices])
                
                print(f"[Debug] bboxes_count: {len(bboxes)}, best_score: {scores[best_idx]:.4f}, avg_confidence: {avg_confidence:.4f}")
                
                if avg_confidence < self.kpt_thr or landmarks_5 is None:
                    # 关键点质量不够，使用bbox对齐
                    print(f"[Debug] Branch: align_with_bbox (Low confidence)")
                    aligned_face = self._align_with_bbox(img_bgr, bbox)
                else:
                    # 使用5点相似变换对齐
                    print(f"[Debug] Branch: align_with_5points")
                    aligned_face = self._align_with_5points(img_bgr, landmarks_5)
            else:
                # 没有关键点，使用bbox对齐
                print(f"[Debug] Branch: align_with_bbox (No keypoints)")
                aligned_face = self._align_with_bbox(img_bgr, bbox)
        else:
            # 只使用bbox对齐
            print(f"[Debug] Branch: align_with_bbox (Use 5 points disabled)")
            aligned_face = self._align_with_bbox(img_bgr, bbox)
        
        # 转换回RGB
        aligned_face_rgb = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)
        return aligned_face_rgb, True
    
    def _extract_5_points(self, keypoints, keypoint_scores):
        """从68点提取5个关键点"""
        landmarks_5 = np.zeros((5, 2), dtype=np.float32)
        
        try:
            if self.point_scheme == 'A-1':
                # 左眼中心
                left_eye_pts = keypoints[self.keypoint_indices['left_eye']]
                landmarks_5[0] = left_eye_pts.mean(axis=0)
                
                # 右眼中心
                right_eye_pts = keypoints[self.keypoint_indices['right_eye']]
                landmarks_5[1] = right_eye_pts.mean(axis=0)
                
                # 鼻尖
                landmarks_5[2] = keypoints[self.keypoint_indices['nose'][0]]
                
                # 左嘴角
                landmarks_5[3] = keypoints[self.keypoint_indices['left_mouth'][0]]
                
                # 右嘴角
                landmarks_5[4] = keypoints[self.keypoint_indices['right_mouth'][0]]
            
            else:  # A-2
                # 左眼中心
                left_eye_pts = keypoints[self.keypoint_indices['left_eye']]
                landmarks_5[0] = left_eye_pts.mean(axis=0)
                
                # 右眼中心
                right_eye_pts = keypoints[self.keypoint_indices['right_eye']]
                landmarks_5[1] = right_eye_pts.mean(axis=0)
                
                # 鼻梁上部
                nose_bridge_pts = keypoints[self.keypoint_indices['nose_bridge']]
                landmarks_5[2] = nose_bridge_pts.mean(axis=0)
                
                # 左鼻翼
                landmarks_5[3] = keypoints[self.keypoint_indices['left_nose'][0]]
                
                # 右鼻翼
                landmarks_5[4] = keypoints[self.keypoint_indices['right_nose'][0]]
            
            return landmarks_5
        except Exception as e:
            warnings.warn(f"Failed to extract 5 points: {e}")
            return None
    
    def _align_with_5points(self, img_bgr, landmarks_5):
        """使用5点相似变换对齐到112x112"""
        # 定义目标模板 (112x112图像中的标准位置)
        # 针对灵长类动物调整：面部更长，眼睛位置更高，鼻子位置更低
        if self.point_scheme == 'A-1':
            # ArcFace风格模板（灵长类调整版）
            # 眼睛Y坐标从51提高到45（更靠上）
            # 鼻尖Y坐标从71降低到75（更靠下）
            # 嘴角Y坐标从92降低到95（更靠下）
            dst_landmarks = np.array([
                [73.5318, 40.0],  # 左眼（提高6.5像素）
                [38.2946, 40.0],  # 右眼（提高6.7像素）
                [56.0252, 75.0],  # 鼻尖（降低4像素）
                [70.7299, 95.0],  # 左嘴角（降低3像素）
                [41.5493, 95.0]   # 右嘴角（降低2.6像素）
            ], dtype=np.float32)
        else:  # A-2
            # 上半脸优先模板（灵长类调整版）
            # 眼睛Y坐标从51提高到45（更靠上）
            # 鼻梁Y坐标从65降低到70（更靠下）
            # 鼻翼Y坐标从75降低到80（更靠下）
            dst_landmarks = np.array([
                [70.3091, 27.3219],  # 左眼
                [40.6757, 25.3547],  # 右眼
                [56.9014, 45.6824],  # 鼻梁/鼻尖
                [66.2801, 74.2042],  # 左鼻翼/左嘴角
                [47.1935, 74.1450],  # 右鼻翼/右嘴角
            ], dtype=np.float32)
        # 最终方案：只使用眼睛2点对齐
        # 原因：灵长类动物的鼻子关键点不够稳定，会导致异常旋转
        # 眼睛是最稳定的特征，只用眼睛2点可以保证对齐质量
        
        src_eyes = landmarks_5[:2]
        dst_eyes = dst_landmarks[:2]
        
        print(f"[Debug] 使用眼睛2点对齐")
        print(f"[Debug] 源眼睛: 左眼=({src_eyes[0, 0]:.1f}, {src_eyes[0, 1]:.1f}), 右眼=({src_eyes[1, 0]:.1f}, {src_eyes[1, 1]:.1f})")
        print(f"[Debug] 目标眼睛: 左眼=({dst_eyes[0, 0]:.1f}, {dst_eyes[0, 1]:.1f}), 右眼=({dst_eyes[1, 0]:.1f}, {dst_eyes[1, 1]:.1f})")
        
        # 使用cv2.estimateAffinePartial2D计算相似变换
        tform, _ = cv2.estimateAffinePartial2D(
            src_eyes, 
            dst_eyes, 
            method=cv2.RANSAC
        )
        
        if tform is None:
            print("[Debug] estimateAffinePartial2D失败，使用简单缩放平移")
            # Fallback: 只用缩放和平移，不旋转
            src_center = src_eyes.mean(axis=0)
            dst_center = dst_eyes.mean(axis=0)
            src_dist = np.linalg.norm(src_eyes[1] - src_eyes[0])
            dst_dist = np.linalg.norm(dst_eyes[1] - dst_eyes[0])
            scale = dst_dist / src_dist
            
            tform = np.array([
                [scale, 0, dst_center[0] - scale * src_center[0]],
                [0, scale, dst_center[1] - scale * src_center[1]]
            ], dtype=np.float32)
        else:
            det = tform[0, 0] * tform[1, 1] - tform[0, 1] * tform[1, 0]
            print(f"[Debug] 变换矩阵行列式: {det:.4f}")
            print(f"[Debug] 变换矩阵:\n{tform}")
        
        # 应用变换
        aligned = cv2.warpAffine(img_bgr, tform, (112, 112), flags=cv2.INTER_LINEAR)
        
        return aligned
    
    def _similarity_transform(self, src_pts, dst_pts):
        """
        计算相似变换矩阵 (使用InsightFace标准方法)
        使用最小二乘法求解相似变换，比cv2.estimateAffinePartial2D更稳定
        """
        assert src_pts.shape == dst_pts.shape
        assert src_pts.shape[0] >= 3
        
        num_pts = src_pts.shape[0]
        
        # 构建线性方程组 Ax = b
        # 相似变换: [x'] = [a -b tx] [x]
        #            [y']   [b  a ty] [y]
        #                              [1]
        A = np.zeros((2 * num_pts, 4), dtype=np.float32)
        b = np.zeros((2 * num_pts, 1), dtype=np.float32)
        
        for i in range(num_pts):
            A[2*i, 0] = src_pts[i, 0]
            A[2*i, 1] = -src_pts[i, 1]
            A[2*i, 2] = 1
            A[2*i, 3] = 0
            
            A[2*i+1, 0] = src_pts[i, 1]
            A[2*i+1, 1] = src_pts[i, 0]
            A[2*i+1, 2] = 0
            A[2*i+1, 3] = 1
            
            b[2*i, 0] = dst_pts[i, 0]
            b[2*i+1, 0] = dst_pts[i, 1]
        
        # 最小二乘求解
        x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        
        # 构建变换矩阵
        a = x[0, 0]
        b_val = x[1, 0]
        tx = x[2, 0]
        ty = x[3, 0]
        
        tform = np.array([
            [a, -b_val, tx],
            [b_val, a, ty]
        ], dtype=np.float32)
        
        return tform
    
    def _align_with_bbox(self, img_bgr, bbox):
        """使用bbox裁剪并resize到112x112"""
        x1, y1, x2, y2 = bbox.astype(int)
        
        # 扩展bbox (增加一些边距)
        w = x2 - x1
        h = y2 - y1
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # 扩展20%
        size = max(w, h) * 1.2
        x1 = int(cx - size / 2)
        y1 = int(cy - size / 2)
        x2 = int(cx + size / 2)
        y2 = int(cy + size / 2)
        
        # 边界检查
        h_img, w_img = img_bgr.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_img, x2)
        y2 = min(h_img, y2)
        
        # 裁剪
        cropped = img_bgr[y1:y2, x1:x2]
        
        # Resize到112x112
        if cropped.size > 0:
            resized = cv2.resize(cropped, (112, 112), interpolation=cv2.INTER_LINEAR)
        else:
            # 如果裁剪失败，返回黑色图像
            resized = np.zeros((112, 112, 3), dtype=np.uint8)
        
        return resized


class CSVFaceDatasetWithPrimateFace(Dataset):
    """从CSV文件加载面孔数据集 + PrimateFace预处理"""
    
    def __init__(
        self, 
        csv_path, 
        image_root, 
        primateface_aligner=None,
        transform=None,
        use_primateface=True
    ):
        """
        参数:
            csv_path: CSV文件路径
            image_root: 图像根目录
            primateface_aligner: PrimateFaceAligner实例
            transform: 图像变换
            use_primateface: 是否使用PrimateFace预处理
        """
        self.df = pd.read_csv(csv_path)
        self.image_root = image_root
        self.primateface_aligner = primateface_aligner
        self.use_primateface = use_primateface and primateface_aligner is not None
        
        # 创建ID到索引的映射
        unique_ids = sorted(self.df['Id'].unique())
        self.id_to_label = {id_val: idx for idx, id_val in enumerate(unique_ids)}
        
        # 添加标签列
        self.df['label'] = self.df['Id'].map(self.id_to_label)
        
        if transform is None:
            # 标准ArcFace预处理
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        else:
            self.transform = transform
        
        # 统计信息
        self.failed_detections = 0
        self.total_processed = 0
        
        print(f"加载数据集: {len(self.df)} 张图像, {len(unique_ids)} 个个体")
        if self.use_primateface:
            print(f"PrimateFace预处理: 启用 (方案: {primateface_aligner.point_scheme})")
        else:
            print("PrimateFace预处理: 禁用")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 构建图像路径
        photo_name = row['Photo_Name']
        individual_id = row['Id']
        img_path = os.path.join(self.image_root, str(individual_id), photo_name)
        
        # 加载图像
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            warnings.warn(f"无法加载图像: {img_path}, 错误: {e}")
            img = Image.new('RGB', (112, 112), (0, 0, 0))
        
        # PrimateFace预处理
        if self.use_primateface:
            aligned_face, success = self.primateface_aligner.detect_and_align(img)
            self.total_processed += 1
            if not success:
                self.failed_detections += 1
            
            # 转换为PIL Image
            img = Image.fromarray(aligned_face)
        else:
            # 标准resize
            img = img.resize((112, 112), Image.BILINEAR)
        
        # 应用变换
        if self.transform:
            img = self.transform(img)
        
        label = torch.tensor(row['label'], dtype=torch.long)
        
        return img, label
    
    def get_num_classes(self):
        """返回类别数量"""
        return len(self.id_to_label)
    
    def get_detection_stats(self):
        """返回检测统计信息"""
        if self.total_processed > 0:
            success_rate = (self.total_processed - self.failed_detections) / self.total_processed
            return {
                'total': self.total_processed,
                'failed': self.failed_detections,
                'success_rate': success_rate
            }
        return None


class CSVFaceTestDatasetWithPrimateFace(Dataset):
    """测试数据集加载器 + PrimateFace预处理"""
    
    def __init__(
        self, 
        csv_path, 
        image_root, 
        primateface_aligner=None,
        transform=None,
        use_primateface=True
    ):
        """
        参数:
            csv_path: CSV文件路径
            image_root: 图像根目录
            primateface_aligner: PrimateFaceAligner实例
            transform: 图像变换
            use_primateface: 是否使用PrimateFace预处理
        """
        self.df = pd.read_csv(csv_path)
        self.image_root = image_root
        self.primateface_aligner = primateface_aligner
        self.use_primateface = use_primateface and primateface_aligner is not None
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        else:
            self.transform = transform
        
        print(f"加载测试数据集: {len(self.df)} 张图像")
        if self.use_primateface:
            print(f"PrimateFace预处理: 启用")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 构建图像路径
        photo_name = row['Photo_Name']
        individual_id = row['Id']
        img_path = os.path.join(self.image_root, str(individual_id), photo_name)
        
        # 加载图像
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            warnings.warn(f"无法加载图像: {img_path}, 错误: {e}")
            img = Image.new('RGB', (112, 112), (0, 0, 0))
        
        # PrimateFace预处理
        if self.use_primateface:
            aligned_face, _ = self.primateface_aligner.detect_and_align(img)
            img = Image.fromarray(aligned_face)
        else:
            img = img.resize((112, 112), Image.BILINEAR)
        
        # 应用变换
        if self.transform:
            img = self.transform(img)
        
        return img, individual_id, photo_name, row.get('actual_age', 0)

