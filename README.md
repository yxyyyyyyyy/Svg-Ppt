# Color Strength SVG

将位图（PNG/JPG）通过“颜色 + 力度联合分割”导出为可编辑 SVG 的纯传统 CV 实现。

## 算法思路

1. **预处理**：可选缩放 + 高斯模糊降噪。
2. **Lab 转换**：RGB → Lab，提取 L 通道作为亮度。
3. **力度图计算**：
   - L 通道（亮度强度）
   - Sobel 梯度幅值（梯度强度）
   - Canny 边缘（边界置信度）
   - 局部颜色跳变（3×3 邻域 Lab 标准差）
   - 组合为 boundary confidence
4. **SLIC 超像素**：初始过分割。
5. **区域特征提取**：每个超像素的 Lab 均值/方差、亮度、梯度、边界、纹理、面积、周长、bbox。
6. **RAG 迭代合并**：
   - 构建区域邻接图（4-邻域）
   - 颜色差 + 亮度差 + 纹理差 + 公共边界强度联合评分
   - 极小/小区域优先吸附
   - 强边界禁止合并
7. **后处理**：
   - 删除极小碎片
   - 小区域吸附
   - 细长结构保护（长宽比/紧致度启发式）
   - 轮廓 Douglas-Peucker 简化
8. **SVG 导出**：每个区域一个 path，填充平均色。

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python main.py --input demo/input.png --output-dir demo_output --verbose
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | 必填 | 输入图片路径 |
| `--output-dir` | `output` | 输出目录 |
| `--resize-max` | `1024` | 最大边长 |
| `--slic-segments` | `400` | SLIC 超像素数量 |
| `--slic-compactness` | `10.0` | SLIC 紧致度 |
| `--merge-threshold` | `0.75` | 合并阈值 |
| `--strong-boundary-threshold` | `0.6` | 强边界禁止合并阈值 |
| `--tiny-area-ratio` | `0.0005` | 极小区域面积比 |
| `--small-area-ratio` | `0.002` | 小区域面积比 |
| `--weight-color` | `0.35` | 颜色权重 |
| `--weight-light` | `0.15` | 亮度权重 |
| `--weight-texture` | `0.10` | 纹理权重 |
| `--weight-boundary` | `0.40` | 边界权重 |
| `--min-region-area` | `50` | 最小导出区域面积 |
| `--simplify-epsilon` | `1.0` | 轮廓简化 epsilon |
| `--verbose` | `False` | 详细输出 |
| `--debug` | `False` | 调试模式 |

## 输出说明

输出目录包含：

- `01_preprocessed.png` — 预处理图
- `02_L_channel.png` — L 通道图
- `03_gradient.png` — 梯度幅值图
- `04_canny.png` — Canny 边缘图
- `05_color_jump.png` — 颜色跳变图
- `06_boundary_confidence.png` — 边界置信度图
- `07_superpixels.png` — 超像素可视化
- `08_merged_labels.png` — 合并后区域标签图
- `09_contours_overlay.png` — 轮廓叠加图
- `10_output.svg` — 最终 SVG
- `summary.json` — 处理摘要

## 已知局限

- 对复杂纹理图可能过度合并或欠合并。
- 细长结构保护为简单启发式，极端情况可能失效。
- 未使用深度学习，语义理解有限。

## 后续可扩展方向

- 引入 Gabor/GLCM 纹理特征替代简单方差。
- 使用更高级的 RAG 合并策略（如层次聚类）。
- 支持交互式参数调优 GUI。
- 对 SVG 路径做曲线拟合（Bézier）以减少节点数。
