import os
import glob
import numpy as np
import torch
import nibabel as nib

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


def main():
    # ---- Paths ----
    dataset_dir = r"D:\VS\data\Task09_Spleen"
    image_dir = os.path.join(dataset_dir, "imagesTr")

    bundle_root = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(bundle_root, "models", "model.pt")

    out_dir = os.path.join(bundle_root, "eval_preproc")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Model path:", model_path)
    print("Image dir :", image_dir)
    print("Out dir   :", out_dir)

    # ---- Model definition (must match the bundle config) ----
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

    # ---- Build file list ----
    img_files = sorted(glob.glob(os.path.join(image_dir, "*.nii.gz")))
    print("Found images:", len(img_files))
    if len(img_files) == 0:
        raise RuntimeError("No images found under imagesTr. Check your dataset path.")

    # ---- Preprocessing (match bundle-style inference) ----
    val_transforms = Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS", labels=None),
            Spacingd(keys=["image"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear",)),
            ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=300, b_min=0.0, b_max=1.0, clip=True),
            CropForegroundd(keys=["image"], source_key="image"),
            EnsureTyped(keys=["image"]),
        ]
    )

    data = [{"image": f} for f in img_files]
    ds = Dataset(data=data, transform=val_transforms)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    # ---- Inference settings ----
    roi_size = (128, 128, 96)
    sw_batch_size = 2

    # ---- Run inference ----
    for idx, batch in enumerate(loader, start=1):
        img = batch["image"].to(device)  # (1,1,H,W,D)

        # Use our own file list to get filename
        in_path = img_files[idx - 1]
        base = os.path.basename(in_path)

        # Read affine from original input file using nibabel
        affine = nib.load(in_path).affine

        with torch.no_grad():
            logits = sliding_window_inference(img, roi_size=roi_size, sw_batch_size=sw_batch_size, predictor=model)
            prob = torch.softmax(logits, dim=1)
            pred = torch.argmax(prob, dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)  # (H,W,D)

        out_path = os.path.join(out_dir, base)
        nib.save(nib.Nifti1Image(pred, affine), out_path)

        if idx <= 3:
            print(f"[{idx}/{len(img_files)}] saved: {out_path}")
        elif idx % 10 == 0:
            print(f"[{idx}/{len(img_files)}] ...")

    print("Done. Predictions saved to:", out_dir)


if __name__ == "__main__":
    main()