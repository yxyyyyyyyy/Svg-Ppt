"""主入口: 基于边框检测的示意图分割与 SVG/PPTX 导出."""

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

from color_strength_svg.io_utils import ensure_dir, read_image, save_json
from color_strength_svg.sam_segment import sam_segment


def export_svg(masks, img_rgb, output_path, min_area=50):
    """导出 SVG: 每个区域使用 clipPath + image."""
    import io
    import base64
    import svgwrite
    from svgwrite import Drawing

    h, w = img_rgb.shape[:2]
    dwg = Drawing(output_path, size=(w, h), profile="full")
    dwg.viewbox(0, 0, w, h)

    pil_img = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    img_href = f"data:image/png;base64,{img_b64}"

    defs = dwg.defs
    piece_count = 0

    for rid, mask in masks.items():
        area = mask.sum()
        if area < min_area:
            continue

        mask_uint8 = (mask > 0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        d = ""
        for cnt in cnts:
            if cv2.contourArea(cnt) < 5:
                continue
            pts = cnt.reshape(-1, 2)
            if len(pts) < 3:
                continue
            parts = [f"M {pts[0][0]},{pts[0][1]}"]
            for pt in pts[1:]:
                parts.append(f"L {pt[0]},{pt[1]}")
            parts.append("Z")
            d += " ".join(parts) + " "

        if not d.strip():
            continue

        clip_id = f"clip_{rid}"
        cp = dwg.clipPath(id=clip_id)
        cp.add(dwg.path(d=d.strip()))
        defs.add(cp)

        img_elem = dwg.image(
            href=img_href,
            insert=(0, 0),
            size=(w, h),
            clip_path=f"url(#{clip_id})",
        )
        dwg.add(img_elem)
        piece_count += 1

    dwg.save()
    return piece_count


def export_png_slices(masks, img_original, output_dir, slice_scale=2):
    """导出 PNG 切片 + 布局 JSON。"""
    slices_dir = os.path.join(output_dir, "slices")
    os.makedirs(slices_dir, exist_ok=True)

    h_orig, w_orig = img_original.shape[:2]
    pieces = []
    piece_count = 0

    for rid, mask in masks.items():
        mask_uint8 = (mask > 0).astype(np.uint8)
        ys, xs = np.where(mask_uint8 > 0)
        if len(ys) == 0:
            continue

        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        h_crop = y2 - y1
        w_crop = x2 - x1

        crop_mask = np.zeros((h_crop, w_crop), dtype=np.uint8)
        crop_mask[ys - y1, xs - x1] = 255

        crop = img_original[y1:y2, x1:x2].copy()

        rgba = np.zeros((h_crop, w_crop, 4), dtype=np.uint8)
        rgba[:, :, :3] = crop
        rgba[:, :, 3] = crop_mask

        if slice_scale > 1:
            rgba = cv2.resize(rgba, (w_crop * slice_scale, h_crop * slice_scale), interpolation=cv2.INTER_LANCZOS4)
            alpha = rgba[:, :, 3]
            rgba[:, :, 3] = np.where(alpha >= 128, 255, 0).astype(np.uint8)

        piece_filename = f"piece_{rid:04d}.png"
        Image.fromarray(rgba).save(os.path.join(slices_dir, piece_filename))

        pieces.append({
            "id": rid,
            "filename": piece_filename,
            "bbox": {"x": x1, "y": y1, "width": rgba.shape[1], "height": rgba.shape[0]},
            "area": int(mask_uint8.sum()),
            "scale": slice_scale,
        })
        piece_count += 1

    layout = {
        "canvas": {"width": w_orig, "height": h_orig},
        "pieces": pieces,
        "scale": slice_scale,
    }
    layout_path = os.path.join(output_dir, "layout.json")
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=2)

    return piece_count, pieces


def export_ppt(slices_dir, layout_path, ppt_path, canvas_size):
    """使用 python-pptx 从 PNG 切片创建 PPT。"""
    try:
        from pptx import Presentation
        from pptx.util import Emu
    except ImportError:
        print("[WARN] python-pptx not installed, skipping PPT export")
        return 0

    prs = Presentation()
    prs.slide_width = Emu(int(canvas_size[0] * 9525))
    prs.slide_height = Emu(int(canvas_size[1] * 9525))

    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    with open(layout_path, "r") as f:
        layout = json.load(f)

    for piece in layout["pieces"]:
        img_path = os.path.join(slices_dir, piece["filename"])
        if not os.path.exists(img_path):
            continue

        bbox = piece["bbox"]
        scale = layout.get("scale", 1)

        left = Emu(int(bbox["x"] * 9525))
        top = Emu(int(bbox["y"] * 9525))
        width = Emu(int(bbox["width"] * 9525 // scale))
        height = Emu(int(bbox["height"] * 9525 // scale))

        slide.shapes.add_picture(img_path, left, top, width, height)

    prs.save(ppt_path)
    return len(layout["pieces"])


def create_ppt_preview(slices_dir, layout_path, output_path, canvas_size):
    """生成 PPT 预览图 - 修复版。"""
    with open(layout_path, "r") as f:
        layout = json.load(f)

    h, w = canvas_size[1], canvas_size[0]
    preview = np.ones((h, w, 3), dtype=np.uint8) * 255

    for piece in layout["pieces"]:
        img_path = os.path.join(slices_dir, piece["filename"])
        if not os.path.exists(img_path):
            continue

        bbox = piece["bbox"]
        scale = layout.get("scale", 1)

        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue

        x = min(bbox["x"], w - 1)
        y = min(bbox["y"], h - 1)
        pw = min(bbox["width"] // scale, w - x)
        ph = min(bbox["height"] // scale, h - y)

        if pw <= 0 or ph <= 0:
            continue

        # 缩放到实际显示尺寸
        img_resized = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_LANCZOS4)

        rh, rw = img_resized.shape[:2]
        if rh != ph or rw != pw:
            continue

        if img_resized.shape[2] == 4:
            alpha = img_resized[:, :, 3].astype(np.float32) / 255.0
            alpha_3 = np.stack([alpha] * 3, axis=2)
            preview_region = preview[y:y + ph, x:x + pw].astype(np.float32)
            img_region = img_resized[:, :, :3].astype(np.float32)
            blended = img_region * alpha_3 + preview_region * (1 - alpha_3)
            preview[y:y + ph, x:x + pw] = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            preview[y:y + ph, x:x + pw] = img_resized

    cv2.imwrite(output_path, cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))


def main() -> int:
    """主流程。"""
    parser = argparse.ArgumentParser(description="Box-based Diagram Segmentation & Export")
    parser.add_argument("--input", required=True, help="输入图片路径")
    parser.add_argument("--output-dir", default="output_box", help="输出目录")
    parser.add_argument("--slice-scale", type=int, default=2, help="切片高清倍数")
    parser.add_argument("--min-area", type=int, default=50, help="最小区域面积")
    parser.add_argument("--skip-ppt", action="store_true", help="跳过 PPT 生成")
    parser.add_argument("--verbose", action="store_true", help="详细输出")
    args = parser.parse_args()

    ensure_dir(args.output_dir)

    if args.verbose:
        print(f"[INFO] 输入: {args.input}")
        print(f"[INFO] 输出: {args.output_dir}")

    # 1. 读取原图
    img_original = read_image(args.input)
    orig_h, orig_w = img_original.shape[:2]
    if args.verbose:
        print(f"[INFO] 原始尺寸: {orig_w}x{orig_h}")

    # 2. SAM 分割
    labels, masks, bboxes = sam_segment(
        img_original,
        model_name="sam_b.pt",
        conf=0.25,
        iou=0.7,
        max_det=300,
        output_dir=args.output_dir,
        verbose=args.verbose,
    )

    n_regions = len(masks)
    if args.verbose:
        print(f"[INFO] 分割区域数量: {n_regions}")

    # 3. 导出 SVG
    svg_path = os.path.join(args.output_dir, "final.svg")
    n_svg = export_svg(masks, img_original, svg_path, min_area=args.min_area)
    if args.verbose:
        print(f"[INFO] SVG 已导出: {svg_path} ({n_svg} pieces)")

    # 4. 导出 PNG 切片
    slices_dir = os.path.join(args.output_dir, "slices")
    n_png, pieces = export_png_slices(
        masks, img_original, args.output_dir, slice_scale=args.slice_scale
    )
    if args.verbose:
        print(f"[INFO] PNG 切片已导出: {n_png} 个 (scale={args.slice_scale}x)")

    # 5. PPT 生成
    if not args.skip_ppt and n_png > 0:
        ppt_path = os.path.join(args.output_dir, "final.pptx")
        try:
            n_shapes = export_ppt(
                slices_dir,
                os.path.join(args.output_dir, "layout.json"),
                ppt_path,
                (orig_w, orig_h),
            )
            if args.verbose:
                print(f"[INFO] PPT 已导出: {ppt_path} ({n_shapes} shapes)")

            ppt_preview_path = os.path.join(args.output_dir, "ppt_preview_hd.png")
            create_ppt_preview(
                slices_dir,
                os.path.join(args.output_dir, "layout.json"),
                ppt_preview_path,
                (orig_w, orig_h),
            )
            if args.verbose:
                print(f"[INFO] PPT 预览: {ppt_preview_path}")
        except Exception as e:
            print(f"[WARN] PPT 生成失败: {e}")
            import traceback
            traceback.print_exc()

    # 6. summary
    summary = {
        "input_size": {"width": orig_w, "height": orig_h},
        "n_regions": n_regions,
        "n_svg_pieces": n_svg,
        "n_png_pieces": n_png,
        "method": "box_segmentation",
        "params": {
            "min_area": args.min_area,
            "slice_scale": args.slice_scale,
        },
    }
    save_json(os.path.join(args.output_dir, "summary.json"), summary)
    if args.verbose:
        print("[INFO] 处理完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
