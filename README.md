#Warmup Demo — 3D CT Spleen Segmentation (MONAI)

This repo contains a reproducible warmup demo for 3D CT spleen segmentation using the MONAI Model Zoo spleen_ct_segmentation bundle.

## Dataset
- Medical Segmentation Decathlon (MSD) **Task09_Spleen**
- Evaluation split: **imagesTr / labelsTr** (**41 cases**)

## Result
- **Mean Dice:** 0.9538 (Std: 0.0281)  
- **Min / Max Dice:** 0.8392 / 0.9792  
- Per-case metrics are exported to `metrics.csv`.

## What’s included
- `eval_on_the_fly.py`  
  On-the-fly evaluation: preprocessing + sliding-window inference + Dice computation (no NIfTI header/affine pitfalls).
- `export_metrics_csv.py`  
  Exports per-case Dice + summary statistics to `metrics.csv`.
- `metrics.csv`  
  Per-case Dice + summary statistics.

## Environment
Recommended (example):
```bash
conda create -n monai_ct python=3.10 -y
conda activate monai_ct
pip install monai[fire] torch numpy nibabel SimpleITK pytorch-ignite huggingface_hub matplotlib