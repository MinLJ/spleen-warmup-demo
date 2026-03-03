import os
import glob
import random
import numpy as np
import matplotlib.pyplot as plt

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRanged,
    CropForegroundd,
    EnsureTyped,
)
from monai.data import Dataset, DataLoader


def main():
    dataset_dir = r"D:\VS\data\Task09_Spleen"
    img_dir = os.path.join(dataset_dir, "imagesTr")
    lab_dir = os.path.join(dataset_dir, "labelsTr")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out_dir, exist_ok=True)

    img_files = sorted(glob.glob(os.path.join(img_dir, "*.nii.gz")))
    lab_files = sorted(glob.glob(os.path.join(lab_dir, "*.nii.gz")))
    lab_map = {os.path.basename(p): p for p in lab_files}

    pairs = [{"image": ip, "label": lab_map[os.path.basename(ip)], "case": os.path.basename(ip)}
             for ip in img_files if os.path.basename(ip) in lab_map]

    print("Matched pairs:", len(pairs))
    if len(pairs) == 0:
        raise RuntimeError("No matched image/label pairs.")

    # Same preprocessing used in your evaluation
    tf = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS", labels=None),
        Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=300, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        EnsureTyped(keys=["image", "label"]),
    ])

    # Choose 10 cases (reproducible)
    random.seed(0)
    chosen = random.sample(pairs, k=min(10, len(pairs)))

    ds = Dataset(data=chosen, transform=tf)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    for i, batch in enumerate(loader):
        case = chosen[i]["case"]
        img = batch["image"][0, 0].detach().cpu().numpy()   # (H,W,D), already normalized to [0,1]
        gt = batch["label"][0, 0].detach().cpu().numpy()    # (H,W,D)

        gt_bin = (gt > 0).astype(np.uint8)

        # pick z slice near GT center (fallback to middle)
        coords = np.argwhere(gt_bin > 0)
        z = int(np.median(coords[:, 2])) if len(coords) > 0 else img.shape[2] // 2

        img2d = img[:, :, z]
        gt2d = gt_bin[:, :, z]

        plt.figure(figsize=(6, 6))
        plt.imshow(img2d, cmap="gray")
        plt.imshow(np.ma.masked_where(gt2d == 0, gt2d), alpha=0.35)
        plt.title(f"{case} | slice z={z}")
        plt.axis("off")

        out_path = os.path.join(out_dir, case.replace(".nii.gz", f"_z{z}.png"))
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()

        print(f"[{i+1}/{len(chosen)}] saved:", out_path)

    print("Saved overlays to:", out_dir)


if __name__ == "__main__":
    main()