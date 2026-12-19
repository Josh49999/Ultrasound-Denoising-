print("Layered Tissue - Tissue C")

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, uniform_filter, median_filter
from skimage.metrics import structural_similarity as ssim
from skimage.restoration import denoise_nl_means

#Noise model: "gaussian" (phase 1) or "speckle" (phase 2)
noise_model = "speckle"


#Realistic speckle: Rayleigh-distributed, with grains the size of the scanner's resolution
def make_speckle(shape, rng, psf_sigma=(1.0, 2.0)):
    real = rng.normal(0, 1, shape)                    #random scatterers (real part)
    imag = rng.normal(0, 1, shape)                    #random scatterers (imaginary part)
    real = gaussian_filter(real, sigma=psf_sigma)     #blur with the PSF to make grains
    imag = gaussian_filter(imag, sigma=psf_sigma)
    amplitude = np.sqrt(real**2 + imag**2)            #magnitude: Rayleigh distributed
    return amplitude / np.mean(amplitude)             #scale so it averages exactly 1


#Create the tissue

np.random.seed(1)

height = 200
width = 200

y, x = np.mgrid[0:height, 0:width]

# Start with a dark grey background
tissue_C = np.ones((height, width)) * 0.35

# Create several irregular horizontal tissue boundaries
boundaries = [25, 55, 90, 125, 165]

for boundary in boundaries:

    # Make each boundary gently uneven
    variation = np.random.normal(0, 1, width)
    variation = gaussian_filter(variation, sigma=10)
    variation = variation / (np.std(variation) + 1e-8) * 4

    curved_boundary = boundary + variation

    # Create a narrow bright echo around each boundary
    distance = np.abs(y - curved_boundary)

    bright_echo = 0.25 * np.exp(-(distance / 2.5)**2)

    tissue_C += bright_echo


# Add different textures within the layers
large_texture = np.random.normal(0, 1, (height, width))
large_texture = gaussian_filter(large_texture, sigma=4)
large_texture = large_texture / np.std(large_texture)

tissue_C += large_texture * 0.06


# Add fine granular texture
fine_texture = np.random.normal(0, 0.07, (height, width))

tissue_C += fine_texture


# Add brightness reduction with depth
depth_variation = np.exp(-y / 250)

tissue_C = tissue_C * depth_variation


#Add noise

if noise_model == "gaussian":
    noise = np.random.normal(1.0, 0.2, tissue_C.shape)
else:
    noise = make_speckle(tissue_C.shape, np.random.default_rng(0))

tissue_C_noise = tissue_C * noise


# Set clean and noisy images
image = tissue_C
image_noise = tissue_C_noise


# Display clean image
plt.figure(figsize=(7, 6))
plt.imshow(image, cmap="gray", vmin=0, vmax=1)
plt.title("Tissue C - Clean Layered Tissue")
plt.axis("off")
plt.show()


# Display noisy image
plt.figure(figsize=(7, 6))
plt.imshow(image_noise, cmap="gray", vmin=0, vmax=1)
plt.title("Tissue C - Layered Tissue with " + noise_model + " noise")
plt.axis("off")
plt.show()


#Anisotropic diffusion

print("Anisotropic Diffusion Method")

#Estimate kappa from the noise in the noisy image
def estimate_kappa(noisy):
    #difference between each pixel and its right-hand neighbour
    diff = np.diff(noisy, axis=1)
    #robust spread of those differences (median ignores the few big edge jumps)
    mad = np.median(np.abs(diff - np.median(diff)))
    #1.4826 converts MAD into a standard deviation for Gaussian noise
    return 1.4826 * mad


#iterations is number of loops, kappa is the edge threshold, gamma is the time step (must be <= 0.25)
def anisotropic_diffusion(image, iterations=20, kappa=0.1, gamma=0.2):
    img = image.copy()

    for i in range(iterations):

        #pad with a copy of the edge pixels so nothing flows out of the image (insulated border)
        padded = np.pad(img, 1, mode="edge")

        #differences to each neighbour
        north = padded[:-2, 1:-1] - img   #pixel above
        south = padded[2:, 1:-1] - img    #pixel below
        east = padded[1:-1, 2:] - img     #pixel to the right
        west = padded[1:-1, :-2] - img    #pixel to the left

        cN = np.exp(-(north/kappa)**2)
        cS = np.exp(-(south/kappa)**2)
        cE = np.exp(-(east/kappa)**2)
        cW = np.exp(-(west/kappa)**2)

        img += gamma * (
            cN*north + cS*south +
            cE*east + cW*west
        )

    return img


kappa = estimate_kappa(image_noise)
print("Estimated kappa:", kappa)

diffusion_filter = anisotropic_diffusion(image_noise, iterations=20, kappa=kappa, gamma=0.2)


#Apply filters

mean_filter = uniform_filter(image_noise, size=3)

median_filter_image = median_filter(image_noise, size=3)

gaussian_filter_image = gaussian_filter(image_noise, sigma=1)


nlm_filter = denoise_nl_means(
    image_noise,
    h=0.1,
    patch_size=5,
    patch_distance=6,
    fast_mode=True
)


# Store all filtered images
filtered_images = {
    "Mean": mean_filter,
    "Median": median_filter_image,
    "Gaussian": gaussian_filter_image,
    "Diffusion": diffusion_filter,
    "NLM": nlm_filter
}


# Display filtered images
for name, filtered in filtered_images.items():

    plt.figure(figsize=(6, 5))
    plt.imshow(filtered, cmap="gray", vmin=0, vmax=1)
    plt.title(name + " Filter")
    plt.axis("off")
    plt.show()


#Measure contrast

# Choose two regions from different layers.
# These are the same regions for every filtered image.

def measure_contrast(img):

    upper_region = np.mean(img[65:85, 40:80])

    lower_region = np.mean(img[135:155, 40:80])

    return upper_region - lower_region


original_contrast = measure_contrast(image)


#Calculate measurements

original_error_std = np.std(image_noise - image)

original_mse = np.mean((image_noise - image)**2)

original_ssim = ssim(image, image_noise, data_range=1)


print("\nCLEAN IMAGE CONTRAST:", original_contrast)

print("\nNOISY IMAGE BASELINE")
print("Error standard deviation:", original_error_std)
print("MSE:", original_mse)
print("SSIM:", original_ssim)


#Filtered measurements

results = {}

for name, filtered in filtered_images.items():

    error_std = np.std(filtered - image)

    contrast = measure_contrast(filtered)

    mse = np.mean((image - filtered)**2)

    similarity = ssim(image, filtered, data_range=1)

    results[name] = [error_std, contrast, mse, similarity]

    print("\n", name, "FILTER")
    print("Error standard deviation:", error_std)
    print("Contrast:", contrast)
    print("MSE:", mse)
    print("SSIM:", similarity)


#Data for graphs

filters = list(results.keys())

error_std = [results[f][0] for f in filters]

contrast = [results[f][1] for f in filters]

mse = [results[f][2] for f in filters]

ssim_values = [results[f][3] for f in filters]


#All graphs

plt.figure()

plt.bar(filters, error_std)


plt.title("Tissue C - Error Standard Deviation (" + noise_model + " noise)")
plt.ylabel("Error standard deviation")
plt.xlabel("Denoising method")

plt.show()


plt.figure()

plt.bar(filters, contrast)


plt.title("Tissue C - Contrast Preservation (" + noise_model + " noise)")
plt.ylabel("Layer contrast")
plt.xlabel("Denoising method")

plt.show()


plt.figure()

plt.bar(filters, mse)


plt.title("Tissue C - Mean Squared Error (" + noise_model + " noise)")
plt.ylabel("MSE")
plt.xlabel("Denoising method")

plt.show()


plt.figure()

plt.bar(filters, ssim_values)


plt.title("Tissue C - Structural Similarity (SSIM) (" + noise_model + " noise)")
plt.ylabel("SSIM")
plt.xlabel("Denoising method")

plt.show()


#Error bars

contrast = measure_contrast

#Repeat the experiment with many different noise patterns

print("\nRepeating with many noise seeds...")

def apply_filters(noisy):
    kappa = estimate_kappa(noisy)
    return {
        "Noisy": noisy,
        "Mean": uniform_filter(noisy, size=3),
        "Median": median_filter(noisy, size=3),
        "Gaussian": gaussian_filter(noisy, sigma=1),
        "Diffusion": anisotropic_diffusion(noisy, iterations=20, kappa=kappa, gamma=0.2),
        "NLM": denoise_nl_means(noisy, h=0.1, patch_size=5, patch_distance=6, fast_mode=True)
    }

n_runs = 30
names = ["Noisy", "Mean", "Median", "Gaussian", "Diffusion", "NLM"]
metrics = ["Error SD", "Contrast", "MSE", "SSIM", "PSNR gain (dB)", "SSIM gain"]

#all_results[filter][metric] will end up as a list of 30 values
all_results = {name: {m: [] for m in metrics} for name in names}

for seed in range(n_runs):

    #new noise pattern each run; the clean tissue stays the same
    rng = np.random.default_rng(seed)
    if noise_model == "gaussian":
        noise = rng.normal(1.0, 0.2, image.shape)
    else:
        noise = make_speckle(image.shape, rng)

    noisy = image * noise

    #baseline: how bad the noisy image is before any filtering
    noisy_mse = np.mean((image - noisy)**2)
    noisy_ssim = ssim(image, noisy, data_range=1)

    for name, filtered in apply_filters(noisy).items():
        mse = np.mean((image - filtered)**2)
        similarity = ssim(image, filtered, data_range=1)

        all_results[name]["Error SD"].append(np.std(filtered - image))
        all_results[name]["Contrast"].append(contrast(filtered))
        all_results[name]["MSE"].append(mse)
        all_results[name]["SSIM"].append(similarity)

        #improvement compared with the noisy image (fair across tissues)
        all_results[name]["PSNR gain (dB)"].append(10 * np.log10(noisy_mse / mse))
        all_results[name]["SSIM gain"].append(similarity - noisy_ssim)


#Round a value to match its uncertainty (2 significant figures in the error)
def show(mean, err):
    if err == 0:
        return f"{mean:.3g} (exact)"
    decimals = max(0, 1 - int(np.floor(np.log10(err))))
    return f"{mean:.{decimals}f} ± {err:.{decimals}f}"


print("\nNoise model:", noise_model)
print("Clean image contrast:", contrast(image))
print(f"\nMean ± standard error over {n_runs} noise seeds")

for name in names:
    print("\n", name)
    for m in metrics:
        values = np.array(all_results[name][m])
        mean = np.mean(values)
        sem = np.std(values, ddof=1) / np.sqrt(n_runs)
        print(f"  {m}: {show(mean, sem)}")