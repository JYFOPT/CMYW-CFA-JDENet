# Complementary CFA and JDENet: Co-Design of CMYW CFA and Joint Demosaicking-Enhancement Network for Low-Light Imaging

Official PyTorch implementation of the paper:

**"Complementary CFA and JDENet: Co-Design of CMYW CFA and Joint Demosaicking-Enhancement Network for Low-Light Imaging"**

Yunfeng Jiang, Fuyu Huang, Ruiqiang Li, Limin Liu, Zhaorui Li, Chaowen Zheng, Kuo Tian, Dan Wang, Dongsheng Wu* (*Corresponding author)

*Knowledge-Based Systems, 2026 (Under review)*

---

## Overview

Low-light color imaging demands higher-sensitivity sensors. The traditional Bayer color filter array (CFA) suffers from low light intake, and existing hand-crafted CFAs are designed separately from demosaicking and enhancement, disrupting the coupling between sampling and reconstruction and hindering end-to-end optimization. To address this, we propose a co-design framework that, for the first time, jointly optimizes the configuration of a complementary **CMYW (cyan, magenta, yellow, white) CFA** and the parameters of a **Joint Demosaicking-Enhancement Network (JDENet)**.

**CFA patterns.** The three compared CFA patterns are illustrated in Fig. 1 of the paper: the conventional Bayer RGGB CFA, the Kodak RGBW CFA, and the complementary CMYW CFA, in which the C, M, and Y filters each transmit two color bands and the W filter is a clear window.

We replace the RGGB pattern with CMYW to improve light efficiency and adopt an improved Gumbel-Softmax function to achieve differentiable channel selection. JDENet decouples processing into a high-sensitivity W detail branch and a spectrally guided CMY color branch, with spatial and channel attention mechanisms. The backbone uses SCERes2B within a U-Net architecture. In the deepest feature extraction stage, a Global and Local Multi-information Fusion Block (GLMIFB) integrates Transformer-based spatial and channel self-attention for global context and channel dependencies, along with a ConvNeXt-based local detail enhancement branch. Training employs L<sub>2</sub> and &Delta;E color loss for balanced reconstruction of detail and color.

**Overall architecture.** As shown in Fig. 2 of the paper, the framework consists of two stages: (1) a learnable CMYW CFA sampling module that converts the low-light scene into a CMYW mosaic, and (2) JDENet, which performs joint demosaicking and enhancement to produce the full-resolution enhanced RGB image.

## Key Contributions

- **Adaptive high-light-intake CMYW CFA design framework** — using improved Gumbel-Softmax reparameterization to overcome the non-differentiability of CFA channel selection, enabling end-to-end joint optimization with the reconstruction network.
- **Joint Demosaicking and Enhancement Network (JDENet)** — a dual-branch network with a high-sensitivity W detail branch and a spectrally guided CMY color branch, integrating SCERes2B and a Global and Local Multi-information Fusion Block (GLMIFB).
- **First public real CMYW low-light enhancement dataset** — 1,016 registered scene pairs, filling a critical gap in complementary-color imaging resources.
- **Balanced hybrid loss function** — combining L<sub>2</sub> and &Delta;E for simultaneous detail preservation and color fidelity.

## Experimental Results

### Comparison with SOTA methods on the SIED dataset (Canon subset)

Ranges from left to right: 0.01–0.1, 0.001–0.01, and 0.0001–0.001 lx.

| Method | Reference | PSNR&uarr; | SSIM&uarr; | LPIPS&darr; | &Delta;E&darr; | PSNR&uarr; | SSIM&uarr; | LPIPS&darr; | &Delta;E&darr; | PSNR&uarr; | SSIM&uarr; | LPIPS&darr; | &Delta;E&darr; |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SID | CVPR'18 | 20.69 | 0.811 | 0.428 | 10.35 | 20.34 | 0.799 | 0.450 | 11.13 | 19.28 | 0.764 | 0.497 | 12.98 |
| DID | ICME'19 | 20.34 | 0.806 | 0.422 | 10.14 | 20.05 | 0.798 | 0.447 | 10.75 | 18.84 | 0.760 | 0.520 | 12.22 |
| SGN | ICCV'19 | 21.79 | 0.813 | 0.421 | 9.84 | 21.07 | 0.800 | 0.447 | 10.30 | 19.42 | 0.762 | 0.514 | 10.80 |
| LLPackNet | BMVC'20 | 20.64 | 0.770 | 0.562 | 10.90 | 20.16 | 0.764 | 0.574 | 11.21 | 18.91 | 0.739 | 0.613 | 12.32 |
| RRT | CVPR'21 | 20.13 | 0.766 | 0.506 | 10.02 | 19.16 | 0.753 | 0.539 | 10.50 | 18.40 | 0.727 | 0.591 | 11.01 |
| LDC | CVPR'20 | 20.51 | 0.785 | 0.537 | 9.95 | 19.97 | 0.741 | 0.625 | 10.16 | 18.93 | 0.720 | 0.666 | 10.83 |
| MCR | CVPR'22 | 21.76 | 0.811 | 0.445 | 9.57 | 21.60 | 0.796 | 0.474 | 9.99 | 19.87 | 0.763 | 0.531 | 10.63 |
| DNF | CVPR'23 | 24.03 | 0.813 | 0.456 | 7.01 | 23.47 | 0.796 | 0.474 | 7.91 | 19.87 | 0.763 | 0.531 | 8.94 |
| RAWMamba | arXiv'24 | 22.63 | 0.791 | 0.461 | 6.70 | 21.99 | 0.782 | 0.482 | 8.30 | 21.05 | 0.757 | 0.521 | 9.17 |
| SIED | ICCV'25 | 24.85 | 0.849 | 0.360 | 7.65 | 24.02 | 0.839 | 0.379 | 8.75 | 22.52 | 0.811 | 0.435 | 10.20 |
| **CMYW & JDENet** | **--** | **28.06** | **0.895** | **0.214** | **6.91** | **27.40** | **0.882** | **0.249** | **8.84** | **26.78** | **0.851** | **0.293** | **9.78** |

### Comparison with SOTA methods on the SIED dataset (Sony subset)

Ranges from left to right: 0.01–0.1, 0.001–0.01, and 0.0001–0.001 lx.

| Method | Reference | PSNR&uarr; | SSIM&uarr; | LPIPS&darr; | &Delta;E&darr; | PSNR&uarr; | SSIM&uarr; | LPIPS&darr; | &Delta;E&darr; | PSNR&uarr; | SSIM&uarr; | LPIPS&darr; | &Delta;E&darr; |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SID | CVPR'18 | 21.93 | 0.811 | 0.471 | 10.68 | 21.68 | 0.804 | 0.483 | 11.48 | 20.23 | 0.774 | 0.514 | 12.33 |
| DID | ICME'19 | 21.64 | 0.802 | 0.478 | 10.56 | 21.24 | 0.788 | 0.502 | 11.20 | 20.46 | 0.767 | 0.532 | 11.69 |
| SGN | ICCV'19 | 22.41 | 0.815 | 0.466 | 9.91 | 22.13 | 0.806 | 0.483 | 10.69 | 20.77 | 0.781 | 0.523 | 11.21 |
| LLPackNet | BMVC'20 | 21.57 | 0.787 | 0.554 | 11.13 | 21.37 | 0.782 | 0.568 | 11.44 | 20.33 | 0.763 | 0.596 | 12.57 |
| RRT | CVPR'21 | 21.11 | 0.773 | 0.540 | 10.87 | 20.95 | 0.777 | 0.552 | 10.39 | 20.49 | 0.756 | 0.600 | 11.36 |
| LDC | CVPR'20 | 21.74 | 0.797 | 0.517 | 10.01 | 21.20 | 0.785 | 0.555 | 10.22 | 19.59 | 0.749 | 0.637 | 10.89 |
| MCR | CVPR'22 | 22.87 | 0.810 | 0.492 | 9.93 | 22.26 | 0.806 | 0.502 | 10.19 | 20.95 | 0.771 | 0.542 | 10.54 |
| DNF | CVPR'23 | 24.24 | 0.814 | 0.473 | 7.25 | 23.91 | 0.807 | 0.497 | 7.95 | 22.42 | 0.785 | 0.531 | 8.65 |
| RAWMamba | arXiv'24 | 23.94 | 0.805 | 0.489 | 7.01 | 23.64 | 0.801 | 0.499 | 8.02 | 21.88 | 0.771 | 0.548 | 9.06 |
| SIED | ICCV'25 | 24.98 | 0.837 | 0.425 | 7.75 | 24.51 | 0.830 | 0.433 | 8.11 | 23.10 | 0.814 | 0.466 | 9.62 |
| **CMYW & JDENet** | **--** | **27.76** | **0.889** | **0.257** | **7.14** | **26.65** | **0.880** | **0.313** | **8.09** | **26.04** | **0.858** | **0.341** | **8.96** |

### Comparison with SOTA methods on our real CMYW dataset

Averaged over the four illuminance ranges (1–10, 0.1–1, 0.01–0.1, and 0.001–0.01 lx):

| Method | Reference | PSNR&uarr; | SSIM&uarr; | LPIPS&darr; |
|---|---|---|---|---|
| SID | CVPR'18 | 26.89 | 0.897 | 0.455 |
| DID | ICME'19 | 26.77 | 0.894 | 0.469 |
| SGN | ICCV'19 | 27.75 | 0.907 | 0.347 |
| LLPackNet | BMVC'20 | 25.41 | 0.840 | 0.498 |
| RRT | CVPR'21 | 26.85 | 0.889 | 0.352 |
| LDC | CVPR'20 | 26.98 | 0.894 | 0.449 |
| MCR | CVPR'22 | 25.28 | 0.870 | 0.467 |
| DNF | CVPR'23 | 29.30 | 0.908 | 0.328 |
| RAWMamba | arXiv'24 | 29.09 | 0.912 | 0.295 |
| SIED | ICCV'25 | 29.38 | 0.915 | 0.246 |
| **CMYW & JDENet** | **--** | **31.28** | **0.932** | **0.203** |

**Qualitative comparison (Canon subset of SIED).** Representative visual results are provided in Fig. 12 of the paper: our method recovers sharper structural details and more faithful colors with fewer artifacts than SGN, RAWMamba, DNF, and SIED.

**Qualitative comparison (Sony subset of SIED).** See Fig. 13 of the paper: our method produces sharper textures and more natural colors than the competing methods.

**Qualitative comparison (real CMYW dataset).** See Fig. 14 of the paper: our method accurately restores the color-checker patches and architectural textures with richer fine-grained details and more faithful colors.

### Comparison of JDENet with other decoders (real CMYW dataset, "Kodak CMYW CFA")

| Decoder | PSNR&uarr; | SSIM&uarr; |
|---|---|---|
| RDNet | 30.12 | 0.911 |
| Uformer | 30.17 | 0.911 |
| UNet | 29.54 | 0.904 |
| SimdUNet | 30.51 | 0.920 |
| **JDENet** | **31.28** | **0.926** |

### Ablation studies (real CMYW dataset)

**Encoder components:**

| Encoder | PSNR&uarr; | SSIM&uarr; |
|---|---|---|
| Bayer CFA | 29.02 | 0.901 |
| Kodak CFA (RGBW) | 29.99 | 0.915 |
| Kodak CMYW CFA | 30.45 | 0.918 |
| Improved Gumbel-Softmax &rarr; Softmax | 30.71 | 0.921 |
| **Learned CMYW CFA (Ours)** | **31.76** | **0.939** |

**Decoder components:**

| Decoder | PSNR&uarr; | SSIM&uarr; |
|---|---|---|
| SCERes2B &rarr; Res2B | 31.19 | 0.922 |
| GLMIFB &rarr; ConvNeXt | 31.21 | 0.922 |
| **JDENet (Ours)** | **31.28** | **0.926** |

## Dataset

We release the first publicly available real CMYW low-light image enhancement dataset, comprising **1,016 registered scene pairs** captured via a split-band acquisition system. The dataset includes:

- Short-exposure CMYW four-band low-light input images
- Long-exposure RGB ground-truth images
- Four illumination ranges: 1–10, 0.1–1, 0.01–0.1, and 0.001–0.01 lx

**Image capture system.** The dataset is captured by a split-band acquisition system: the seven sub-band images (R, G, B, C, M, Y, W) are sequentially acquired through a filter wheel and then recombined into the corresponding CFAs (see Fig. 7 of the paper).

**Dataset Download:** [Baidu Netdisk](https://pan.baidu.com/s/1M17r9g9meAIPgnSPSp-kMg?pwd=1111) (Extraction code: `1111`)

## Repository Structure

```
CMYW-CFA-JDENet/
├── train/
│   ├── train_learn_cmyw_to_rgb.py        # Training on synthetic CMYW data
│   └── train_learn_cmyw_to_rgb_real.py   # Training on real CMYW dataset
├── Test/
│   ├── Test_learn_cmyw_to_rgb.py         # Testing on synthetic CMYW data
│   └── Test_learn_cmyw_to_rgb_real.py    # Testing on real CMYW dataset
├── data/          # Dataset directory
├── nets/          # Network definitions (JDENet, SCERes2B, GLMIFB, and baselines)
├── utils/         # Utility functions (config, logger, loss, metrics, optimizer, scheduler)
├── shutters/      # CFA pattern (shutter) definitions
├── Proxy/         # Proxy (interpolation) functions for CFA sampling
├── Soft_max/      # Improved Gumbel-Softmax implementation
├── place2/        # Dataset loading / preprocessing scripts
├── psnr_ssim/     # PSNR/SSIM evaluation helpers
├── src/           # Additional source files (data IO, models)
├── snapshots/     # Model checkpoint saving directory
├── docs/figures/  # Figures used in this README
└── README.md      # This file
```

## Code Running Guide

### Environment Installation

We use PyTorch for training and testing. Assuming you have Anaconda installed:

```bash
conda create -n cmyw_jdenet python=3.8
conda activate cmyw_jdenet
pip install -r requirements.txt
```

> Note: `mmcv` is only required by `nets/msanet.py` (an optional baseline network). The JDENet training/testing pipeline does not depend on it.

### Data Preparation

**Option 1: Synthetic CMYW Data (SIED Dataset)**

We use the SIED dataset for synthetic experiments.

1. Download the SIED dataset.
2. Preprocess the RAW images to obtain 16-bit linear RGB images using RawPy.
3. Convert RGB images to CMYW four-channel images using the linear transformation:

   `C = G + B,  M = R + B,  Y = R + G,  W = R + G + B`
4. Adjust the exposure ratio to simulate short-exposure low-light inputs, and inject noise following the noise synthesis method of the SIED dataset paper.
5. Save the synthesized CMYW data as `.npy` files and place them in the `data/` directory.

**Option 2: Real CMYW Dataset**

1. Download our real CMYW dataset from [Baidu Netdisk](https://pan.baidu.com/s/1M17r9g9meAIPgnSPSp-kMg?pwd=1111) (Extraction code: `1111`).
2. Place the dataset in the `data/real_cmyw/` directory:

```
data/real_cmyw/
├── train/          # 936 pairs
└── test/           # 80 pairs
```

### Training

**Train on Synthetic CMYW Data (SIED):**

```bash
python train/train_learn_cmyw_to_rgb.py --split 'train' --root ./data/canon

python train/train_learn_cmyw_to_rgb.py \
    --root ./data/canon \
    --snapshot ./snapshots \
    --max_epochs 100 \
    --batch_size 24 \
    --cfa_size 4 \
    --mlr 1e-3 \
    --slr 2e-4 \
    --w_zhi 0.0001 \
    --alpha 10 \
    --bool_noise
```

**Train on Real CMYW Dataset:**

```bash
python train/train_learn_cmyw_to_rgb_real.py --split 'train' --root ./data/real_cmyw
```

### Testing

**Test on Synthetic Data:**

```bash
python Test/Test_learn_cmyw_to_rgb.py \
    --test_epoch lcmyw_20 \
    --split 'test' \
    --root ./data/canon \
    --save_image_dir ./results
```

**Test on Real CMYW Dataset:**

```bash
python Test/Test_learn_cmyw_to_rgb_real.py \
    --test_epoch lcmyw_20 \
    --split 'test' \
    --root ./data/real_cmyw \
    --save_image_dir ./results
```

### Key Parameters

| Parameter | Description |
|---|---|
| `--root` | Dataset root directory |
| `--snapshot` | Model checkpoint saving directory |
| `--save_image_dir` | Reconstructed image saving directory |
| `--test_epoch` | Checkpoint file name for validation/testing |
| `--continue_epoch` | Checkpoint starting point for resuming training |
| `--resume` | Whether to resume training from checkpoint |
| `--block_size` | Image crop size for training (e.g., 128×128) |
| `--cfa_size` | CFA pattern size (e.g., 4 for 4×4) |
| `--max_epochs` | Total training epochs |
| `--batch_size` | Batch size |
| `--mlr` | Decoder network learning rate |
| `--slr` | Encoder (CFA) learning rate |
| `--w_zhi` | CFA weight initialization value |
| `--alpha` | Temperature coefficient for Gumbel-Softmax |
| `--tau_g` | Noise term temperature coefficient |
| `--bool_noise` | Whether to add noise during training |
| `--noise_std` | Noise standard deviation level |
| `--loss` | Loss function selection (L2 or &Delta;E) |
| `--decoder` | Decoder network selection (JDENet) |

## Evaluation Metrics

We use three full-reference metrics for quantitative evaluation:

- **PSNR** (Peak Signal-to-Noise Ratio) — measures global quality attributes such as brightness and contrast
- **SSIM** (Structural Similarity Index) — evaluates similarity by jointly considering luminance, contrast, and structural information
- **LPIPS** (Learned Perceptual Image Patch Similarity) — captures subtle perceptual differences aligned with human visual perception

The test scripts (`Test/Test_learn_cmyw_to_rgb.py` and `Test/Test_learn_cmyw_to_rgb_real.py`) automatically compute and print the mean PSNR/SSIM/LPIPS over the test set (based on the `piq` and `lpips` packages). Standalone PSNR/SSIM helper functions are also provided in `psnr_ssim/PSNR_SSIM.py`:

```python
from psnr_ssim.PSNR_SSIM import calc_psnr, calc_ssim
psnr_score = calc_psnr(gt_path, pred_path)
ssim_score = calc_ssim(gt_path, pred_path)
```

## Citation

If you find this work useful for your research, please consider citing our paper:

```bibtex
@article{jiang2026complementary,
  title={Complementary CFA and JDENet: Co-Design of CMYW CFA and Joint Demosaicking-Enhancement Network for Low-Light Imaging},
  author={Jiang, Yunfeng and Huang, Fuyu and Li, Ruiqiang and Liu, Limin and Li, Zhaorui and Zheng, Chaowen and Tian, Kuo and Wang, Dan and Wu, Dongsheng},
  journal={Knowledge-Based Systems},
  year={2026},
  note={Under review}
}
```

Dataset citation:

```bibtex
@dataset{jiang2026cmyw,
  title={Real CMYW Low-Light Image Enhancement Dataset},
  author={Jiang, Yunfeng and Wu, Dongsheng and others},
  year={2026},
  note={Available at: https://pan.baidu.com/s/1M17r9g9meAIPgnSPSp-kMg?pwd=1111, Extraction code: 1111}
}
```

## Contact

If you have any questions, please feel free to contact us via Paper_Research_opt@163.com.
