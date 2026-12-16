"""Arrange VisDrone-MOT ground truth and your prediction files in the folder layout TrackEval expects.

Usage:
    python scripts/prepare_trackeval.py ANNOTATIONS_DIR PREDICTIONS_DIR OUT_DIR [person|vehicle]

ANNOTATIONS_DIR  VisDrone-MOT annotations folder (one <sequence>.txt per sequence)
PREDICTIONS_DIR  folder with one <sequence>.txt per sequence written by `python -m aerialtrack track`
OUT_DIR          where the TrackEval layout is created
The chosen group is mapped to the single "pedestrian" class that TrackEval's MOTChallenge reader evaluates.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aerialtrack.data import (  # noqa: E402
    DET_PERSON_IDS, DET_VEHICLE_IDS, PERSON_CLASSES, VEHICLE_CLASSES,
)


def main() -> None:
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    ann_dir, pred_dir, out_dir = sys.argv[1:4]
    group = sys.argv[4] if len(sys.argv) > 4 else "person"
    gt_classes = PERSON_CLASSES if group == "person" else VEHICLE_CLASSES
    pred_classes = DET_PERSON_IDS if group == "person" else DET_VEHICLE_IDS

    seqs = sorted(f[:-4] for f in os.listdir(ann_dir) if f.endswith(".txt") and os.path.exists(os.path.join(pred_dir, f)))
    if not seqs:
        sys.exit("No sequence has both an annotation file and a prediction file with the same name.")
    os.makedirs(os.path.join(out_dir, "gt"), exist_ok=True)
    tracker_dir = os.path.join(out_dir, "trackers", "aerialtrack", "data")
    os.makedirs(tracker_dir, exist_ok=True)

    for seq in seqs:
        n_frames = 0
        gt_lines = []
        with open(os.path.join(ann_dir, seq + ".txt"), encoding="utf-8") as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) < 8:
                    continue
                cat, score = int(float(p[7])), float(p[6])
                fr = int(float(p[0]))
                n_frames = max(n_frames, fr)
                if cat in gt_classes and score != 0:
                    gt_lines.append(f"{fr},{int(float(p[1]))},{p[2]},{p[3]},{p[4]},{p[5]},1,1,1\n")
        pred_lines = []
        with open(os.path.join(pred_dir, seq + ".txt"), encoding="utf-8") as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) < 8:
                    continue
                n_frames = max(n_frames, int(p[0]))
                if int(float(p[7])) in pred_classes:
                    pred_lines.append(f"{p[0]},{p[1]},{p[2]},{p[3]},{p[4]},{p[5]},{p[6]},-1,-1,-1\n")
        sdir = os.path.join(out_dir, "gt", seq)
        os.makedirs(os.path.join(sdir, "gt"), exist_ok=True)
        with open(os.path.join(sdir, "gt", "gt.txt"), "w", encoding="utf-8") as f:
            f.writelines(gt_lines)
        with open(os.path.join(sdir, "seqinfo.ini"), "w", encoding="utf-8") as f:
            f.write(f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=30\nseqLength={n_frames}\nimWidth=0\nimHeight=0\nimExt=.jpg\n")
        with open(os.path.join(tracker_dir, seq + ".txt"), "w", encoding="utf-8") as f:
            f.writelines(pred_lines)
    with open(os.path.join(out_dir, "seqmap.txt"), "w", encoding="utf-8") as f:
        f.write("name\n" + "\n".join(seqs) + "\n")
    print(f"Prepared {len(seqs)} sequence(s) in {out_dir} for group '{group}'")


if __name__ == "__main__":
    main()
