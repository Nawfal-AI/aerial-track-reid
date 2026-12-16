"""Train a person re-identification network (OSNet) with torchreid.

Usage:
    python scripts/train_reid.py DATA_ROOT OUT_DIR [EPOCHS] [ARCH]
Defaults: 60 epochs, osnet_x0_25

DATA_ROOT must contain train/, query/ and gallery/ folders of cropped person images named
like 0007_c2s1_000451_00.jpg (person id, then camera id), the Market-1501 convention.
See scripts/convert_identity_folders.py to build that layout from per identity folders.

Requires torch and torchreid:
    pip install torch torchvision
    pip install git+https://github.com/KaiyangZhou/deep-person-reid.git
This script was written against the public torchreid API but has not been executed in the
sandbox where this repository was generated (no GPU, no dataset). Run it on a small
subset first.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    root, out_dir = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    arch = sys.argv[4] if len(sys.argv) > 4 else "osnet_x0_25"

    import torch
    import torchreid
    from torchreid.data.datasets import ImageDataset

    from aerialtrack.data import load_reid_folder

    class FolderReID(ImageDataset):
        dataset_dir = ""

        def __init__(self, root="", **kwargs):
            base = os.path.abspath(os.path.expanduser(root))
            tp, tpid, tc = load_reid_folder(os.path.join(base, "train"))
            qp, qpid, qc = load_reid_folder(os.path.join(base, "query"))
            gp, gpid, gc = load_reid_folder(os.path.join(base, "gallery"))
            relabel = {p: i for i, p in enumerate(sorted(set(tpid.tolist())))}
            train = [(p, relabel[int(i)], int(c)) for p, i, c in zip(tp, tpid, tc)]
            query = [(p, int(i), int(c)) for p, i, c in zip(qp, qpid, qc)]
            gallery = [(p, int(i), int(c)) for p, i, c in zip(gp, gpid, gc)]
            super().__init__(train, query, gallery, **kwargs)

    torchreid.data.register_image_dataset("folder_reid", FolderReID)
    use_gpu = torch.cuda.is_available()
    dm = torchreid.data.ImageDataManager(
        root=root, sources="folder_reid", targets="folder_reid", height=256, width=128,
        batch_size_train=64, batch_size_test=128, transforms=["random_flip", "random_crop", "color_jitter"],
        workers=4, use_gpu=use_gpu,
    )
    model = torchreid.models.build_model(name=arch, num_classes=dm.num_train_pids, loss="softmax", pretrained=True)
    if use_gpu:
        model = model.cuda()
    optimizer = torchreid.optim.build_optimizer(model, optim="adam", lr=0.0015)
    scheduler = torchreid.optim.build_lr_scheduler(optimizer, lr_scheduler="cosine", max_epoch=epochs)
    engine = torchreid.engine.ImageSoftmaxEngine(dm, model, optimizer=optimizer, scheduler=scheduler, label_smooth=True, use_gpu=use_gpu)
    engine.run(save_dir=out_dir, max_epoch=epochs, eval_freq=5, print_freq=20, test_only=False)
    with open(os.path.join(out_dir, "arch.txt"), "w", encoding="utf-8") as f:
        f.write(f"{arch}\n{dm.num_train_pids}\n")
    print("Saved checkpoints in", out_dir, "(model.pth.tar-<epoch>). Export with scripts/export_onnx.py")


if __name__ == "__main__":
    main()
