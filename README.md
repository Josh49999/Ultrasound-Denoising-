# Ultrasound-Denoising-
# Denoising Synthetic Ultrasound Images

Code for my BSc project (PHYS3018, University of Southampton): testing which synthetic tissue images can be recovered best from multiplicative Gaussian noise and realistic speckle, and by which denoising filter.

## Scripts

| File | Image |
|---|---|
| `squares.py` | Squares (control image with sharp edges) |
| `tissueA.py` | Tissue A (homogeneous, fine texture) |
| `tissueB.py` | Tissue B (heterogeneous, smooth patches) |
| `tissueC.py` | Tissue C (layered, darker with depth) |

Each script builds its clean 200 × 200 image, adds noise, applies five filters (mean, median, Gaussian, anisotropic diffusion, non-local means) and reports the PSNR gain and SSIM gain as mean ± standard error over 30 noise seeds.

## Choosing the phase

Set `noise_model` near the top of each script:

- `noise_model = "gaussian"`: phase 1, multiplicative Gaussian noise (20% spread)
- `noise_model = "speckle"`: phase 2, simulated speckle (blurred complex Gaussian fields, Rayleigh-distributed)

## Reproducibility

- Clean images use a fixed random seed (1).
- Noise realisations use seeds 0–29, the same in both phases.

## Requirements

Python 3 with NumPy, SciPy, scikit-image and Matplotlib:

    pip install numpy scipy scikit-image matplotlib

Run a script with, for example:

    python tissueA.py
