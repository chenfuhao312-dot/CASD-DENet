# CASD-DENet: Context-Aware Spatial-Angular-Disparity and Detail-Enhancement Network for Light Field Image Super-Resolution

This repository provides the official PyTorch implementation of **CASD-DENet**, a context-aware spatial-angular-disparity and detail-enhancement network for light field image super-resolution.

CASD-DENet is designed for **light field image super-resolution (LFSR)** and supports both **×2** and **×4** reconstruction settings. The released implementation uses a compact **3×3 light field view configuration**, where each light field sample contains 9 sub-aperture images.

## Highlights

* **Context-Aware Spatial-Angular-Disparity Modeling**
  CASD-DENet jointly exploits spatial textures, angular dependencies, and disparity-aware structures for light field SR.

* **CASD Block**
  The core feature interaction block integrates spatial-angular aggregation, dual-axis parallax reasoning, and view-aware calibration.

* **Dual-Axis Parallax Reasoner**
  Horizontal and vertical angular-disparity dependencies are modeled separately to better capture light field geometry.

* **VAC Calibrator Module**
  View-aware context calibration adaptively modulates features according to angular-view statistics.

* **DBDE Module**
  A dual-branch detail-enhancement module strengthens low-frequency structure preservation and high-frequency detail reconstruction.

* **Support for ×2 and ×4 SR**
  The training and testing scripts support both scale factors through the `--scale` argument.

## Repository Structure

A recommended repository structure is shown below:

```text
CASD-DENet/
├── casd_denet.py              # Network architecture
├── train_casd_denet.py        # Training script
├── test_casd_denet.py         # Testing / evaluation script
├── checkpoints/               # Saved checkpoints
│   ├── CASD-DENet_x2/
│   └── CASD-DENet_x4/
├── logs/                      # Training logs
├── visuals/                   # Training visualizations
├── test_results/              # Evaluation results
├── README.md
└── requirements.txt
```

If your current files are named as follows:

```text
CASD-DENe_x4_code.py
train_x4_code.py
test_x4_code.py
```

it is recommended to rename them before uploading to GitHub:

```bash
mv CASD-DENe_x4_code.py casd_denet.py
mv train_x4_code.py train_casd_denet.py
mv test_x4_code.py test_casd_denet.py
```

The model file itself supports different scale factors through `scale_factor`, so the same architecture file can be used for both ×2 and ×4 settings.

## Requirements

The code is implemented with PyTorch. The following environment is recommended:

```text
Python >= 3.8
PyTorch >= 1.12
torchvision
numpy
Pillow
tqdm
```

Install dependencies with:

```bash
pip install torch torchvision numpy pillow tqdm
```

You may also create a `requirements.txt` file:

```text
torch
torchvision
numpy
Pillow
tqdm
```

and install with:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

The training and testing scripts expect the dataset to be organized as follows:

```text
MVSR_Dataset/
└── dataset_3/
    └── LF3x3_rgb/
        ├── train/
        │   ├── scene_001/
        │   │   ├── HR/
        │   │   │   ├── view_01.png
        │   │   │   ├── view_02.png
        │   │   │   └── ...
        │   │   ├── LR_x2/
        │   │   │   ├── view_01.png
        │   │   │   ├── view_02.png
        │   │   │   └── ...
        │   │   └── LR_x4/
        │   │       ├── view_01.png
        │   │       ├── view_02.png
        │   │       └── ...
        │   └── ...
        ├── val/
        ├── test_EPFL/
        ├── test_HCInew/
        ├── test_HCIold/
        ├── test_INRIA/
        └── test_STF/
```

Each scene should contain:

```text
HR/      # 9 high-resolution light field views
LR_x2/   # 9 low-resolution views for ×2 SR
LR_x4/   # 9 low-resolution views for ×4 SR
```

The implementation assumes a **3×3 light field**, i.e., 9 views per scene. The view files are loaded in sorted order, so please make sure the filenames follow a consistent angular-view order.

## Training

### Train CASD-DENet for ×4 SR

```bash
python train_casd_denet.py \
  --network ./casd_denet.py \
  --data-root ./MVSR_Dataset \
  --scale 4 \
  --save-dir ./checkpoints/CASD-DENet_x4 \
  --log-dir ./logs/CASD-DENet_x4 \
  --vis-dir ./visuals/CASD-DENet_x4
```

### Train CASD-DENet for ×2 SR

```bash
python train_casd_denet.py \
  --network ./casd_denet.py \
  --data-root ./MVSR_Dataset \
  --scale 2 \
  --save-dir ./checkpoints/CASD-DENet_x2 \
  --log-dir ./logs/CASD-DENet_x2 \
  --vis-dir ./visuals/CASD-DENet_x2
```

The main training options include:

```bash
--scale              Super-resolution scale factor, 2 or 4
--feat-ch            Feature channel width
--epochs             Number of training epochs
--batch-size         Training batch size
--grad-accum         Gradient accumulation steps
--resume-from        Path to checkpoint for resuming training
--resume-full        Resume optimizer, scheduler, and scaler states
```

During training, checkpoints will be saved to the specified `save-dir`, including:

```text
best_raw_psnr.pth
best_raw_ssim.pth
best_ema_psnr.pth
best_ema_ssim.pth
last.pth
epoch_xxx.pth
```

Training logs are saved under `logs/`, and center-view visualization results are saved under `visuals/`.

## Evaluation

### Test ×4 Model

```bash
python test_casd_denet.py \
  --network ./casd_denet.py \
  --train-file ./train_casd_denet.py \
  --data-root ./MVSR_Dataset \
  --checkpoint ./checkpoints/CASD-DENet_x4/best_raw_psnr.pth \
  --save-dir ./test_results/CASD-DENet_x4/test_STF \
  --split test_STF \
  --scale 4
```

### Test ×2 Model

```bash
python test_casd_denet.py \
  --network ./casd_denet.py \
  --train-file ./train_casd_denet.py \
  --data-root ./MVSR_Dataset \
  --checkpoint ./checkpoints/CASD-DENet_x2/best_raw_psnr.pth \
  --save-dir ./test_results/CASD-DENet_x2/test_STF \
  --split test_STF \
  --scale 2
```

To evaluate on multiple datasets, change the `--split` argument:

```bash
--split test_EPFL
--split test_HCInew
--split test_HCIold
--split test_INRIA
--split test_STF
```

Example for evaluating the ×4 model on five datasets:

```bash
for split in test_EPFL test_HCInew test_HCIold test_INRIA test_STF
do
  python test_casd_denet.py \
    --network ./casd_denet.py \
    --train-file ./train_casd_denet.py \
    --data-root ./MVSR_Dataset \
    --checkpoint ./checkpoints/CASD-DENet_x4/best_raw_psnr.pth \
    --save-dir ./test_results/CASD-DENet_x4/${split} \
    --split ${split} \
    --scale 4
done
```

## Evaluation Metrics

The evaluation script reports average:

```text
PSNR
SSIM
```

Metrics are computed on the luminance channel and averaged over all 9 light field views.

For each tested scene, the script also saves center-view visual results:

```text
LR image
SR image
GT image
```

The final results are saved as:

```text
test_summary.txt
test_metrics.csv
```

## Model Input and Output

CASD-DENet uses the following tensor layout:

```text
[B, A, C, H, W]
```

where:

```text
B: batch size
A: number of angular views, A = U × V
C: number of image channels
H, W: spatial height and width
```

For the released 3×3 light field setting:

```text
A = 9
```

The model outputs a dictionary containing:

```text
sr          # reconstructed RGB light field
sr_y        # reconstructed Y-channel light field
y_base      # upsampled base Y component
y_residual  # predicted Y residual component
```

## Notes on ×2 and ×4 Versions

The same codebase can be used for both ×2 and ×4 SR by changing the `--scale` argument.

For ×2:

```bash
--scale 2
--save-dir ./checkpoints/CASD-DENet_x2
--log-dir ./logs/CASD-DENet_x2
--vis-dir ./visuals/CASD-DENet_x2
```

For ×4:

```bash
--scale 4
--save-dir ./checkpoints/CASD-DENet_x4
--log-dir ./logs/CASD-DENet_x4
--vis-dir ./visuals/CASD-DENet_x4
```

Please make sure that the corresponding dataset folders `LR_x2` and `LR_x4` are available before training or testing.

## Pretrained Models

Pretrained checkpoints can be placed under:

```text
checkpoints/CASD-DENet_x2/
checkpoints/CASD-DENet_x4/
```

For example:

```text
checkpoints/CASD-DENet_x4/best_raw_psnr.pth
checkpoints/CASD-DENet_x2/best_raw_psnr.pth
```

Then run the testing script with the corresponding checkpoint path.

## Citation

If this repository is useful for your research, please consider citing our paper:

```bibtex
@article{casd_denet,
  title   = {CASD-DENet: Context-Aware Spatial-Angular-Disparity and Detail-Enhancement Network for Light Field Image Super-Resolution},
  author  = {Author Name and Author Name},
  journal = {To be updated},
  year    = {2026}
}
```

## License

This project is released for academic research purposes. Please refer to the license file for more details.

## Acknowledgement

This implementation is built with PyTorch. We thank the light field image super-resolution community for providing public datasets, evaluation protocols, and open-source baselines.
