"""PASCAL VOC xml to YOLO txt conversion, for the infrared datasets LLVIP and HIT-UAV.

LLVIP ships paired visible and infrared images with VOC xml boxes (one class, person). HIT-UAV is an
infrared aerial dataset (persons, cars, bicycles and other vehicles). Both can be converted with this
module. Dataset licences differ, so check them before redistributing anything. This module only does the
file format work and never downloads data.
"""
from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Tuple


def parse_voc_xml(path: str) -> Tuple[int, int, List[Tuple[str, float, float, float, float]]]:
    """Returns (width, height, [(class_name, xmin, ymin, xmax, ymax), ...])."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    w, h = int(float(size.findtext("width"))), int(float(size.findtext("height")))
    boxes = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        boxes.append((
            (obj.findtext("name") or "").strip(),
            float(bb.findtext("xmin")), float(bb.findtext("ymin")), float(bb.findtext("xmax")), float(bb.findtext("ymax")),
        ))
    return w, h, boxes


def voc_to_yolo_lines(w: int, h: int, boxes: Sequence[Tuple[str, float, float, float, float]], class_map: Dict[str, int]) -> List[str]:
    """One line per box: class cx cy w h, all normalised. Classes not in class_map are dropped."""
    lines = []
    for name, x1, y1, x2, y2 in boxes:
        if name not in class_map:
            continue
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{class_map[name]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def convert_voc_folder(xml_dir: str, image_dir: str, out_dir: str, class_names: Sequence[str], image_exts: Sequence[str] = (".jpg", ".jpeg", ".png"), link: bool = False) -> Dict[str, int]:
    """Convert every xml in xml_dir. Images are copied (or symlinked) next to labels in out_dir/images and out_dir/labels."""
    class_map = {n: i for i, n in enumerate(class_names)}
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
    stats = {"images": 0, "boxes": 0, "missing_image": 0}
    for fn in sorted(os.listdir(xml_dir)):
        if not fn.endswith(".xml"):
            continue
        stem = fn[:-4]
        img_path: Optional[str] = next((os.path.join(image_dir, stem + e) for e in image_exts if os.path.exists(os.path.join(image_dir, stem + e))), None)
        if img_path is None:
            stats["missing_image"] += 1
            continue
        w, h, boxes = parse_voc_xml(os.path.join(xml_dir, fn))
        lines = voc_to_yolo_lines(w, h, boxes, class_map)
        with open(os.path.join(out_dir, "labels", stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        dst = os.path.join(out_dir, "images", os.path.basename(img_path))
        if not os.path.exists(dst):
            (os.symlink if link else shutil.copy2)(os.path.abspath(img_path) if link else img_path, dst)
        stats["images"] += 1
        stats["boxes"] += len(lines)
    return stats
