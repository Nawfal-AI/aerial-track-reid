"""Run the TrackEval reference implementation (HOTA, CLEAR MOT, Identity) on a prepared folder.

Usage:
    python scripts/run_trackeval.py PREPARED_DIR [OUT_JSON] [real|synthetic]

With OUT_JSON the metrics are also written in the result envelope used by `python -m aerialtrack summarize`.
Use `real` only for numbers from real footage. The default label is synthetic.

Install TrackEval first:
    pip install git+https://github.com/JonathonLuiten/TrackEval.git
"""
import os
import sys

import numpy as np

# TrackEval (last updated 2022) uses NumPy aliases that were removed in NumPy 1.24.
# Restoring them here avoids having to patch the TrackEval source.
for _name, _type in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _name):
        setattr(np, _name, _type)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    root = os.path.abspath(sys.argv[1])
    import trackeval

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"USE_PARALLEL": False, "PRINT_CONFIG": False, "PLOT_CURVES": False,
                     "OUTPUT_EMPTY_CLASSES": False, "TIME_PROGRESS": False})
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({
        "GT_FOLDER": os.path.join(root, "gt"),
        "TRACKERS_FOLDER": os.path.join(root, "trackers"),
        "OUTPUT_FOLDER": os.path.join(root, "results"),
        "TRACKERS_TO_EVAL": ["aerialtrack"],
        "SEQMAP_FILE": os.path.join(root, "seqmap.txt"),
        "SKIP_SPLIT_FOL": True,
        "DO_PREPROC": False,
        "PRINT_CONFIG": False,
    })
    metrics_cfg = {"METRICS": ["HOTA", "CLEAR", "Identity"], "THRESHOLD": 0.5}
    evaluator = trackeval.Evaluator(eval_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA(metrics_cfg), trackeval.metrics.CLEAR(metrics_cfg), trackeval.metrics.Identity(metrics_cfg)]
    res, _ = evaluator.evaluate([dataset], metrics)
    combined = res["MotChallenge2DBox"]["aerialtrack"]["COMBINED_SEQ"]["pedestrian"]
    print("HOTA  %.2f" % (100 * np.mean(combined["HOTA"]["HOTA"])))
    print("DetA  %.2f" % (100 * np.mean(combined["HOTA"]["DetA"])))
    print("AssA  %.2f" % (100 * np.mean(combined["HOTA"]["AssA"])))
    print("MOTA  %.2f" % (100 * combined["CLEAR"]["MOTA"]))
    print("IDF1  %.2f" % (100 * combined["Identity"]["IDF1"]))
    print("IDSW  %d" % combined["CLEAR"]["IDSW"])
    if len(sys.argv) > 2:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from aerialtrack.summary import envelope, save_result

        source = sys.argv[3] if len(sys.argv) > 3 else "synthetic"
        metrics = {"HOTA": float(100 * np.mean(combined["HOTA"]["HOTA"])), "DetA": float(100 * np.mean(combined["HOTA"]["DetA"])),
                   "AssA": float(100 * np.mean(combined["HOTA"]["AssA"])), "MOTA": float(100 * combined["CLEAR"]["MOTA"]),
                   "IDF1": float(100 * combined["Identity"]["IDF1"]), "IDSW": int(combined["CLEAR"]["IDSW"])}
        out = os.path.abspath(sys.argv[2])
        print("wrote", save_result(envelope("trackeval", metrics, data_source=source, notes="TrackEval reference implementation."),
                                   os.path.dirname(out), os.path.splitext(os.path.basename(out))[0]))


if __name__ == "__main__":
    main()
