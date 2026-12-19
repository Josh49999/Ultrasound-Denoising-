print("Uniform Texture - Tissue A")

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import zoom, gaussian_filter, uniform_filter, median_filter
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


#Create Tissue

np.random.seed(1)

tissue_A = np.ones((200, 200)) * 0.5

# Add larger, gradual brightness variations
large_texture = np.random.normal(0, 0.04, (20, 20))

# Enlarge the texture
large_texture = zoom(large_texture, 10)

# Smooth the larger variations
large_texture = gaussian_filter(large_texture, sigma=5)

# Add smaller natural granular variations
small_texture = np.random.normal(0, 0.04, tissue_A.shape)

# Combine both types of texture
tissue_A = tissue_A + large_texture + small_texture


#Add noise

if noise_model == "gaussian":
    noise = np.random.normal(1.0, 0.2, tissue_A.shape)
else:
    noise = make_speckle(tissue_A.shape, np.random.default_rng(0))

tissue_A_noise = tissue_A * noise


image = tissue_A
image_noise = tissue_A_noise


# Display clean image
plt.figure()
plt.imshow(image, cmap="gray", vmin=0, vmax=1)
plt.title("Tissue A - Homogeneous Tissue")
plt.axis("off")
plt.show()

# Display noisy image
plt.figure()
plt.imshow(image_noise, cmap="gray", vmin=0, vmax=1)
plt.title("Tissue A - Homogeneous Tissue with " + noise_model + " noise")
plt.axis("off")
plt.show()


#Mean filter

print("Mean denoising method")

mean_filter_image = uniform_filter(image_noise, size=3)

plt.figure()
plt.imshow(mean_filter_image, cmap="gray", vmin=0, vmax=1)
plt.title("With Mean Filter")
plt.axis("off")
plt.show()


#Median filter

print("Median denoising method")

median_filter_image = median_filter(image_noise, size=3)

plt.figure()
plt.imshow(median_filter_image, cmap="gray", vmin=0, vmax=1)
plt.title("With Median Filter")
plt.axis("off")
plt.show()


#Gaussian filter

print("Gaussian denoising method")

gaussian_filter_image = gaussian_filter(image_noise, sigma=1)

plt.figure()
plt.imshow(gaussian_filter_image, cmap="gray", vmin=0, vmax=1)
plt.title("With Gaussian Filter")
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

diffusion_filter_image = anisotropic_diffusion(image_noise, iterations=20, kappa=kappa, gamma=0.2)

plt.figure()
plt.imshow(diffusion_filter_image, cmap="gray", vmin=0, vmax=1)
plt.title("With Diffusion Filter")
plt.axis("off")
plt.show()


#NLM filter

print("Non-Local Means Filtering")

nlm_filter_image = denoise_nl_means(
    image_noise,
    h=0.1,
    patch_size=5,
    patch_distance=6,
    fast_mode=True
)

plt.figure()
plt.imshow(nlm_filter_image, cmap="gray", vmin=0, vmax=1)
plt.title("With Non-Local Means Filter")
plt.axis("off")
plt.show()


#Store filters

filtered_images = {
    "Mean": mean_filter_image,
    "Median": median_filter_image,
    "Gaussian": gaussian_filter_image,
    "Diffusion": diffusion_filter_image,
    "NLM": nlm_filter_image
}


#Measure how good the filters are

# Calculate original noisy image measurements

original_error_std = np.std(image_noise - image)

original_texture = np.std(image)

original_mse = np.mean((image - image_noise)**2)

original_ssim = ssim(image, image_noise, data_range=1)


# Calculate measurements for each filter

error_std = []
texture = []
mse = []
ssim_values = []

for name, filtered_image in filtered_images.items():

    error = np.std(filtered_image - image)

    texture_value = np.std(filtered_image)

    mse_value = np.mean((image - filtered_image)**2)

    ssim_value = ssim(image, filtered_image, data_range=1)

    error_std.append(error)
    texture.append(texture_value)
    mse.append(mse_value)
    ssim_values.append(ssim_value)

    print("\n", name, "Filter Results")

    print("Error standard deviation:", error)
    print("Texture standard deviation:", texture_value)
    print("MSE:", mse_value)
    print("SSIM:", ssim_value)


#Make the graphs

filters = ["Mean", "Median", "Gaussian", "Diffusion", "NLM"]


# Graph 1: Error standard deviation

plt.figure(figsize=(8, 5))
plt.bar(filters, error_std)
plt.title("Error Standard Deviation - Tissue A (" + noise_model + " noise)")
plt.ylabel("Standard Deviation")
plt.xlabel("Denoising Method")
plt.tight_layout()
plt.show()


# Graph 2: Texture variation

plt.figure(figsize=(8, 5))
plt.bar(filters, texture)
plt.title("Texture Variation - Tissue A (" + noise_model + " noise)")
plt.ylabel("Image Standard Deviation")
plt.xlabel("Denoising Method")
plt.tight_layout()
plt.show()


# Graph 3: Mean squared error

plt.figure(figsize=(8, 5))
plt.bar(filters, mse)
plt.title("Mean Squared Error (MSE) - Tissue A (" + noise_model + " noise)")
plt.ylabel("MSE")
plt.xlabel("Denoising Method")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Graph 4: Structural similarity

plt.figure(figsize=(8, 5))
plt.bar(filters, ssim_values)
plt.title("Structural Similarity (SSIM) - Tissue A (" + noise_model + " noise)")
plt.ylabel("SSIM")
plt.xlabel("Denoising Method")
plt.tight_layout()
plt.show()


#Error bars

def contrast(img):
    return np.std(img)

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