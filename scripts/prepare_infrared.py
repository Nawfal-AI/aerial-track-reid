"""Convert an infrared detection dataset from PASCAL VOC xml to a YOLO folder and write a data yaml.

Usage:
    python scripts/prepare_infrared.py llvip  LLVIP_ROOT   OUT_DIR
    python scripts/prepare_infrared.py hituav HITUAV_ROOT  OUT_DIR

LLVIP_ROOT is expected to hold Annotations/ and infrared/train, infrared/test (and visible/train, visible/test).
HIT-UAV is distributed in several layouts, so pass --xml-dir and --image-dir explicitly if the defaults
do not match your download. Check each dataset's licence before use. Only the format conversion is done here.

The script writes OUT_DIR/ir/{train,val}/ and OUT_DIR/rgb/{train,val}/ (LLVIP only has both), plus
OUT_DIR/ir.yaml and OUT_DIR/rgb.yaml for Ultralytics. NOT RUN against the real datasets in this repository.
The conversion code itself is covered by tests/test_lowlight.py on small synthetic xml files.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aerialtrack.vocyolo import convert_voc_folder  # noqa: E402

CLASSES = {"llvip": ["person"], "hituav": ["Person", "Car", "Bicycle", "OtherVehicle"]}


def write_yaml(path: str, root: str, names) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(root)}\ntrain: train/images\nval: val/images\nnames:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(CLASSES))
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--xml-dir")
    ap.add_argument("--image-dir")
    a = ap.parse_args()
    names = CLASSES[a.dataset]
    if a.dataset == "llvip":
        xml = a.xml_dir or os.path.join(a.root, "Annotations")
        for mod, sub in (("ir", "infrared"), ("rgb", "visible")):
            for split_out, split_in in (("train", "train"), ("val", "test")):
                img = os.path.join(a.root, sub, split_in)
                stats = convert_voc_folder(xml, img, os.path.join(a.out, mod, split_out), names)
                print(mod, split_out, stats)
            write_yaml(os.path.join(a.out, f"{mod}.yaml"), os.path.join(a.out, mod), names)
    else:
        xml = a.xml_dir or os.path.join(a.root, "Annotations")
        img = a.image_dir or os.path.join(a.root, "images")
        stats = convert_voc_folder(xml, img, os.path.join(a.out, "ir", "train"), names)
        print("ir all", stats, "(split train and val yourself, for example by sequence, to avoid leakage between neighbouring frames)")
        write_yaml(os.path.join(a.out, "ir.yaml"), os.path.join(a.out, "ir"), names)


if __name__ == "__main__":
    main()
