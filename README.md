# Denoising Synthetic Ultrasound Images

Code for my BSc project (PHYS3018, University of Southampton): testing which synthetic tissue images can be recovered best from multiplicative Gaussian noise and realistic speckle, and by which denoising filter.

## Scripts

| Image | Phase 1 (Gaussian noise) | Phase 2 (speckle) |
|---|---|---|
| Squares (control image with sharp edges) | `Ultrasound_project_1.py` | `Ultrasound_project_1(speckle).py` |
| Tissue A (homogeneous, fine texture) | `Ultrasound_project_2.py` | `Ultrasound_project_2(speckle).py` |
| Tissue B (heterogeneous, smooth patches) | `Ultrasound_project_3.py` | `Ultrasound_project_3(speckle).py` |
| Tissue C (layered, darker with depth) | `Ultrasound_project_4.py` | `Ultrasound_project_4(speckle).py` |

Each script builds its clean 200 × 200 image, adds noise, applies five filters (mean, median, Gaussian, anisotropic diffusion, non-local means) and reports the PSNR gain and SSIM gain as mean ± standard error over 30 noise seeds.

- Phase 1: multiplicative Gaussian noise (20% spread)
- Phase 2: simulated speckle (blurred complex Gaussian fields, Rayleigh-distributed)

## Reproducibility

- Clean images use a fixed random seed (1).
- Noise realisations use seeds 0–29, the same in both phases.

## Requirements

Python 3 with NumPy, SciPy, scikit-image and Matplotlib:

    pip install numpy scipy scikit-image matplotlib

Run a script with, for example:

    python Ultrasound_project_2.py
