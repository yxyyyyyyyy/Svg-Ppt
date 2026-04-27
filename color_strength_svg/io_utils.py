"""输入输出工具."""

import os
import json
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from numpy.typing import NDArray


def read_image(path: str) -> NDArray[np.uint8]:
    """读取图片为 RGB 数组 (H, W, 3)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"图片不存在: {path}")
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def save_image(path: str, img: NDArray[np.uint8]) -> None:
    """保存 RGB 图片."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def save_json(path: str, data: Dict[str, Any]) -> None:
    """保存 JSON 文件."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def ensure_dir(path: str) -> str:
    """确保目录存在并返回绝对路径."""
    os.makedirs(path, exist_ok=True)
    return os.path.abspath(path)
