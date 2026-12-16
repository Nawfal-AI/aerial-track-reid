"""Label Studio import and export, so the labeling step of the loop is concrete.

Flow:
  1. The current detector predicts on the images selected by active learning.
  2. yolo_to_ls_tasks writes those predictions as pre annotations. The annotator corrects boxes instead of
     drawing them, which is much faster, and the original model version is stored for later analysis.
  3. The annotator exports JSON from Label Studio.
  4. labelstudio_export_to_yolo turns the corrected annotations back into YOLO label lines.

Label Studio stores rectangles as percentages of the image size with the top left corner. This module
only handles that format conversion. It has been tested on hand written JSON here, and not against a
running Label Studio server.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse

LS_CONFIG_TEMPLATE = """<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
{labels}
  </RectangleLabels>
</View>"""


def ls_label_config(class_names: Sequence[str]) -> str:
    return LS_CONFIG_TEMPLATE.format(labels="\n".join(f'    <Label value="{n}"/>' for n in class_names))


def _rect_result(cls_name: str, cx: float, cy: float, w: float, h: float, W: int, H: int, score: Optional[float] = None) -> Dict:
    r = {
        "from_name": "label", "to_name": "image", "type": "rectanglelabels", "original_width": W, "original_height": H,
        "image_rotation": 0,
        "value": {"x": (cx - w / 2) * 100.0, "y": (cy - h / 2) * 100.0, "width": w * 100.0, "height": h * 100.0,
                  "rotation": 0, "rectanglelabels": [cls_name]},
    }
    if score is not None:
        r["score"] = float(score)
    return r


def yolo_to_ls_tasks(items: Sequence[Dict], class_names: Sequence[str], url_prefix: str = "/data/local-files/?d=", model_version: str = "detector") -> List[Dict]:
    """items: [{"image": "frames/a.jpg", "width": W, "height": H, "boxes": [(cls, cx, cy, w, h, score), ...]}, ...]
    with normalised YOLO boxes. Returns a list of Label Studio tasks with predictions."""
    tasks = []
    for it in items:
        W, H = int(it["width"]), int(it["height"])
        results = [_rect_result(class_names[int(c)], cx, cy, w, h, W, H, s) for c, cx, cy, w, h, s in it.get("boxes", [])]
        scores = [r["score"] for r in results if "score" in r]
        pred = {"model_version": model_version, "score": float(sum(scores) / len(scores)) if scores else 0.0, "result": results}
        tasks.append({"data": {"image": url_prefix + it["image"]}, "predictions": [pred]})
    return tasks


def write_tasks(tasks: Sequence[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(tasks), f, indent=2)


def _image_key(url: str, strip_prefix_sep: Optional[str] = None) -> str:
    u = urlparse(url)
    q = u.query
    name = unquote(os.path.basename(q.split("d=", 1)[1]) if "d=" in q else os.path.basename(u.path))
    if strip_prefix_sep and strip_prefix_sep in name:  # uploads get a hash prefix, for example 1a2b3c4d-name.jpg
        name = name.split(strip_prefix_sep, 1)[1]
    return os.path.splitext(name)[0]


def labelstudio_export_to_yolo(export: Sequence[Dict], class_names: Sequence[str], strip_prefix_sep: Optional[str] = None) -> Dict[str, List[str]]:
    """Corrected annotations to YOLO lines, keyed by image stem. For tasks with several annotations the
    most recently updated one that is not cancelled wins. Tasks with no usable annotation are left out, so
    they never become empty (all negative) labels by accident."""
    idx = {n: i for i, n in enumerate(class_names)}
    out: Dict[str, List[str]] = {}
    for task in export:
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue
        ann = max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
        lines = []
        for r in ann.get("result", []):
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            name = v["rectanglelabels"][0]
            if name not in idx:
                continue
            x, y, w, h = v["x"] / 100.0, v["y"] / 100.0, v["width"] / 100.0, v["height"] / 100.0
            lines.append(f"{idx[name]} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
        out[_image_key(task["data"]["image"], strip_prefix_sep)] = lines
    return out


def write_yolo_labels(labels: Dict[str, List[str]], out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    for stem, lines in labels.items():
        with open(os.path.join(out_dir, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
    return len(labels)


def annotation_effort(export: Sequence[Dict]) -> Dict[str, float]:
    """How much the annotators changed the model's pre annotations: a measure of how useful they were.
    Counts boxes kept as predicted (same label, IoU at least 0.7) versus added and removed."""
    import numpy as np

    from .boxes import iou_matrix

    kept = added = removed = 0
    for task in export:
        preds = task.get("predictions") or []
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not preds or not anns:
            continue

        def boxes(res):
            return [(r["value"]["rectanglelabels"][0], [r["value"]["x"], r["value"]["y"], r["value"]["x"] + r["value"]["width"], r["value"]["y"] + r["value"]["height"]])
                    for r in res if r.get("type") == "rectanglelabels"]

        pb, ab = boxes(preds[0]["result"]), boxes(anns[-1]["result"])
        used = set()
        for name, box in ab:
            best, bj = 0.0, -1
            for j, (pn, pbox) in enumerate(pb):
                if j in used or pn != name:
                    continue
                v = float(iou_matrix(np.array([box]), np.array([pbox]))[0, 0])
                if v > best:
                    best, bj = v, j
            if best >= 0.7:
                kept += 1
                used.add(bj)
            else:
                added += 1
        removed += len(pb) - len(used)
    total_pred = kept + removed
    return {"kept": kept, "added": added, "removed": removed, "precision_of_preannotations": kept / total_pred if total_pred else 0.0}
