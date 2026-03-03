import os
import glob
import numpy as np
import torch

from monai.networks.nets import UNet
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Model :", model_path)

    # ---- Model definition must match the bundle ----
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm="batch",
    ).to(device)

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print("Loaded model weights.")

    # ---- Build matched image/label pairs by filename ----
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.nii.gz")))
    lab_files = sorted(glob.glob(os.path.join(lab_dir, "*.nii.gz")))
    lab_map = {os.path.basename(p): p for p in lab_files}

    pairs = []
    for ip in img_files:
        key = os.path.basename(ip)
        if key in lab_map:
            pairs.append({"image": ip, "label": lab_map[key]})

    print("Matched pairs:", len(pairs))
    if len(pairs) == 0:
        raise RuntimeError("No matched image/label pairs. Check filenames under imagesTr/labelsTr.")

    # ---- Preprocessing (bundle-style) ----
    tf = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS", labels=None),
            Spacingd(
                keys=["image", "label"],
                pixdim=(1.5, 1.5, 2.0),
                mode=("bilinear", "nearest"),
            ),
            ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=300, b_min=0.0, b_max=1.0, clip=True),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            EnsureTyped(keys=["image", "label"]),
        ]
    )

    ds = Dataset(data=pairs, transform=tf)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    roi_size = (128, 128, 96)
    sw_batch_size = 2

    scores = []

    # Debug: check first case foreground voxels
    printed = False

    for batch in loader:
        img = batch["image"].to(device)    # (1,1,H,W,D)
        lab = batch["label"].to(device)    # (1,1,H,W,D)

        with torch.no_grad():
            logits = sliding_window_inference(img, roi_size=roi_size, sw_batch_size=sw_batch_size, predictor=model)
            pred = torch.argmax(torch.softmax(logits, dim=1), dim=1)  # (1,H,W,D)

        gt = (lab[:, 0] > 0)  # (1,H,W,D) bool
        pr = (pred > 0)

        if not printed:
            printed = True
            print("DEBUG gt voxels:", int(gt.sum().item()), "pred voxels:", int(pr.sum().item()))
            print("DEBUG shapes:", tuple(gt.shape), tuple(pr.shape))

        d = dice(pr.detach().cpu().numpy(), gt.detach().cpu().numpy())
        scores.append(d)

    scores = np.array(scores, dtype=np.float32)
    print(f"Mean Dice: {scores.mean():.4f}, Std: {scores.std():.4f}")
    print(f"Min Dice: {scores.min():.4f}, Max Dice: {scores.max():.4f}")


if __name__ == "__main__":
    main()