"""基于 SAM (Segment Anything Model) 的图像分割."""

import cv2
import numpy as np
from typing import Dict, Tuple, List
from ultralytics import SAM


def sam_segment(
    img: np.ndarray,
    model_name: str = "sam_b.pt",
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
    output_dir: str = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], List[Tuple[int, int, int, int]]]:
    """使用 SAM 分割图像中的对象。

    返回:
        labels: (H, W) 标签图
        masks: {label_id: mask_array} 掩码字典
        bboxes: [(x1, y1, x2, y2), ...] 边界框列表
    """
    h, w = img.shape[:2]

    if verbose:
        print(f"[INFO] 加载 SAM 模型: {model_name}")

    model = SAM(model_name)

    # 运行推理
    results = model(img, conf=conf, iou=iou, max_det=max_det, verbose=False)
    result = results[0]

    masks = {}
    bboxes = []
    label_id = 0

    if result.masks is not None:
        for idx in range(len(result.masks)):
            mask = result.masks[idx].data[0].cpu().numpy()
            # 缩放到原图尺寸
            if mask.shape[0] != h or mask.shape[1] != w:
                mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0.5).astype(np.uint8)

            # 过滤太小的 mask
            if mask.sum() < 50:
                continue

            masks[label_id] = mask
            label_id += 1

    # 获取边界框
    if result.boxes is not None:
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = box.astype(int)
            bboxes.append((x1, y1, x2, y2))

    # 构建标签图
    labels = np.zeros((h, w), dtype=np.int32)
    for lid, mask in masks.items():
        labels[mask > 0] = lid + 1

    if verbose:
        print(f"[INFO] SAM 分割完成: {len(masks)} 个区域")

    # 保存调试图
    if output_dir and verbose:
        _save_sam_debug(img, masks, output_dir)

    return labels, masks, bboxes


def _save_sam_debug(img: np.ndarray, masks: dict, output_dir: str):
    """保存 SAM 分割调试图。"""
    import os
    from PIL import Image

    h, w = img.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.RandomState(42)
    colors = rng.randint(50, 255, size=(len(masks) + 1, 3), dtype=np.uint8)

    for lid, mask in masks.items():
        overlay[mask > 0] = colors[lid]

    blended = (img * 0.4 + overlay * 0.6).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "sam_preview.png"),
                cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

    # Alpha debug
    alpha_debug = np.zeros((h, w, 4), dtype=np.uint8)
    rng2 = np.random.RandomState(123)
    for lid, mask in masks.items():
        color = rng2.randint(50, 255, size=3, dtype=np.uint8)
        alpha_debug[mask > 0, :3] = color
        alpha_debug[mask > 0, 3] = 255
    Image.fromarray(alpha_debug).save(os.path.join(output_dir, "alpha_debug.png"))
