"""Build a Market-1501 style train/query/gallery layout from a folder with one sub folder per identity.

Usage:
    python scripts/convert_identity_folders.py SRC_DIR OUT_DIR [TRAIN_FRACTION] [SEED]

SRC_DIR layout:   SRC_DIR/<identity>/<any image files>
Output names:     0007_c1s1_000001_00.jpg (id, camera, sequence, frame, box index)

Identities are split into train and test (TRAIN_FRACTION of identities, default 0.5).
For each test identity the first half of its images become the query (camera 1) and the rest the
gallery (camera 2). This is a PROXY protocol: the camera labels are artificial so that the standard
"ignore same id and same camera" rule does not discard everything. It is useful for quick
experiments. It is not the official protocol of any dataset, so do not report it as such.
If your dataset provides real camera or altitude labels, encode them in the file names instead.
"""
import os
import random
import shutil
import sys

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    src, out = sys.argv[1], sys.argv[2]
    frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    ids = sorted(d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d)))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_train = int(len(ids) * frac)
    for split in ("train", "query", "gallery"):
        os.makedirs(os.path.join(out, split), exist_ok=True)
    counts = {"train": 0, "query": 0, "gallery": 0}
    for k, ident in enumerate(ids):
        pid = k + 1
        files = sorted(f for f in os.listdir(os.path.join(src, ident)) if f.lower().endswith(IMG_EXT))
        if k < n_train:
            for j, f in enumerate(files):
                ext = os.path.splitext(f)[1].lower()
                shutil.copy(os.path.join(src, ident, f), os.path.join(out, "train", f"{pid:04d}_c{1 + j % 2}s1_{j:06d}_00{ext}"))
                counts["train"] += 1
        else:
            half = max(1, len(files) // 2)
            for j, f in enumerate(files):
                ext = os.path.splitext(f)[1].lower()
                split, cam = ("query", 1) if j < half else ("gallery", 2)
                shutil.copy(os.path.join(src, ident, f), os.path.join(out, split, f"{pid:04d}_c{cam}s1_{j:06d}_00{ext}"))
                counts[split] += 1
    print(f"{n_train} train identities, {len(ids) - n_train} test identities; images: {counts}")


if __name__ == "__main__":
    main()
