import os
import glob
import csv
import numpy as np
import torch

from monai.networks.nets import UNet
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, CropForegroundd, EnsureTyped
)
from monai.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    denom = a.sum() + b.sum()
    return 1.0 if denom == 0 else 2.0 * inter / denom


def main():
    dataset_dir = r"D:\VS\data\Task09_Spleen"
    img_dir = os.path.join(dataset_dir, "imagesTr")
    lab_dir = os.path.join(dataset_dir, "labelsTr")

    bundle_root = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(bundle_root, "models", "model.pt")
    out_csv = os.path.join(bundle_root, "metrics.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNet(
        spatial_dims=3, in_channels=1, out_channels=2,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm="batch",
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    img_files = sorted(glob.glob(os.path.join(img_dir, "*.nii.gz")))
    lab_files = sorted(glob.glob(os.path.join(lab_dir, "*.nii.gz")))
    lab_map = {os.path.basename(p): p for p in lab_files}

    pairs = [{"image": ip, "label": lab_map[os.path.basename(ip)], "case": os.path.basename(ip)}
             for ip in img_files if os.path.basename(ip) in lab_map]

    tf = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS", labels=None),
        Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=300, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        EnsureTyped(keys=["image", "label"]),
    ])

    ds = Dataset(data=pairs, transform=tf)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    roi_size = (128, 128, 96)
    sw_batch_size = 2

    rows = []
    scores = []

    for i, batch in enumerate(loader):
        case = pairs[i]["case"]
        img = batch["image"].to(device)
        lab = batch["label"].to(device)

        with torch.no_grad():
            logits = sliding_window_inference(img, roi_size=roi_size, sw_batch_size=sw_batch_size, predictor=model)
            pred = torch.argmax(torch.softmax(logits, dim=1), dim=1)  # (1,H,W,D)

        gt = (lab[:, 0] > 0).detach().cpu().numpy()
        pr = (pred > 0).detach().cpu().numpy()

        d = dice(pr, gt)
        scores.append(d)

        rows.append([case, f"{d:.6f}", int(gt.sum()), int(pr.sum())])

    scores = np.array(scores, dtype=np.float32)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "dice", "gt_foreground_voxels", "pred_foreground_voxels"])
        w.writerows(rows)
        w.writerow([])
        w.writerow(["mean", f"{scores.mean():.6f}"])
        w.writerow(["std", f"{scores.std():.6f}"])
        w.writerow(["min", f"{scores.min():.6f}"])
        w.writerow(["max", f"{scores.max():.6f}"])

    print("Saved:", out_csv)
    print(f"Mean Dice: {scores.mean():.4f} (Std {scores.std():.4f}) | Min {scores.min():.4f} | Max {scores.max():.4f}")


if __name__ == "__main__":
    main()