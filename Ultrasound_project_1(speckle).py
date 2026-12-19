print("Medical physics project")

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import uniform_filter, median_filter, gaussian_filter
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


#Make the image

#create array
image = np.zeros((200,200))
#make background gray
image[:, :] = 0.5

#create organs
image[40:80, 40:80] = 0.9

image[120:160, 40:80] = 0.2

image[80:100, 110:170] = 0.8

#create image
plt.imshow(image, cmap="gray", vmin=0, vmax=1)
plt.title("First artificial ultrasound image")
plt.axis("off")
plt.show()


#Add noise to the image

#Make it reproducible
np.random.seed(1)

if noise_model == "gaussian":
    noise = np.random.normal(loc=1.0, scale=0.2, size=image.shape)
else:
    noise = make_speckle(image.shape, np.random.default_rng(0))

image_noise = image * noise

plt.figure()
plt.imshow(image_noise, cmap="gray", vmin=0, vmax=1)
plt.title("Noisy Image (" + noise_model + " noise)")
plt.axis("off")
plt.show()

#Original contrast between the bright and dark squares (same for every filter)
original_contrast = np.mean(image[40:80, 40:80]) - np.mean(image[120:160, 40:80])
print("Original contrast:", original_contrast)

#How noisy the image is before any filtering
noise_before = np.std(image_noise - image)
print("Original error standard deviation (graininess):", noise_before)


#Mean Filter Denoising
print("Mean denoising method")

#use scipy built in algorithm
mean_filter = uniform_filter(image_noise, size=3)

#Display image
plt.figure()
plt.imshow(mean_filter, cmap="gray", vmin=0, vmax=1)
plt.title("With mean filter")
plt.axis("off")
plt.show()

#Finds standard deviation of the error
noise_after = np.std(mean_filter - image)
print("Mean error standard deviation (graininess):", noise_after)

#Measure contrast after mean filtering
mean_contrast = np.mean(mean_filter[40:80, 40:80]) - np.mean(mean_filter[120:160, 40:80])
print("Mean filter contrast:", mean_contrast)

mse_mean = np.mean((image - mean_filter)**2)
print("Mean MSE:", mse_mean)

ssim_mean = ssim(image, mean_filter, data_range=1)
print("Mean SSIM:", ssim_mean)


#Median filter denoising
print("Median denoising method")

Median_filter = median_filter(image_noise, size=3)

#show image
plt.figure()
plt.imshow(Median_filter, cmap="gray", vmin=0, vmax=1)
plt.title("With median filter")
plt.axis("off")
plt.show()

noise_after = np.std(Median_filter - image)
print("Median error standard deviation (graininess):", noise_after)

#Measure contrast after median filtering
median_contrast = np.mean(Median_filter[40:80, 40:80]) - np.mean(Median_filter[120:160, 40:80])
print("Median filter contrast:", median_contrast)

mse_median = np.mean((image - Median_filter)**2)
print("Median MSE:", mse_median)

ssim_median = ssim(image, Median_filter, data_range=1)
print("Median SSIM:", ssim_median)


#Gaussian filter
print("Gaussian filter")

Gaussian_filter = gaussian_filter(image_noise, sigma=1)

plt.figure()
plt.imshow(Gaussian_filter, cmap="gray", vmin=0, vmax=1)
plt.title("With gaussian filter")
plt.axis("off")
plt.show()

noise_after = np.std(Gaussian_filter - image)
print("Gaussian error standard deviation (graininess):", noise_after)

#Measure contrast after gaussian filtering
Gaussian_contrast = np.mean(Gaussian_filter[40:80, 40:80]) - np.mean(Gaussian_filter[120:160, 40:80])
print("Gaussian filter contrast:", Gaussian_contrast)

mse_gaussian = np.mean((image - Gaussian_filter)**2)
print("Gaussian MSE", mse_gaussian)

ssim_gaussian = ssim(image, Gaussian_filter, data_range=1)
print("Gaussian SSIM:", ssim_gaussian)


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

plt.figure()
plt.imshow(diffusion_filter, cmap="gray", vmin=0, vmax=1)
plt.title("With diffusion filter")
plt.axis("off")
plt.show()

noise_after = np.std(diffusion_filter - image)
print("Diffusion error standard deviation (graininess):", noise_after)

#Measure contrast after diffusion filtering
diffusion_contrast = np.mean(diffusion_filter[40:80, 40:80]) - np.mean(diffusion_filter[120:160, 40:80])
print("Diffusion filter contrast:", diffusion_contrast)

mse_diffusion = np.mean((image - diffusion_filter)**2)
print("diffusion MSE", mse_diffusion)

ssim_diffusion = ssim(image, diffusion_filter, data_range=1)
print("diffusion SSIM:", ssim_diffusion)


#Non local means filtering
print("Non local means filtering")

#Non-local means filter
nlm_filter = denoise_nl_means(
    image_noise,
    h=0.1,                #how strongly noise is removed
    patch_size=5,         #compares 5 by 5 patches
    patch_distance=6,     #searches for similar patches in a certain distance
    fast_mode=True        #faster verion of the algorithm
)

#display image
plt.figure()
plt.imshow(nlm_filter, cmap="gray", vmin=0, vmax=1)
plt.title("With Non-Local Means Filter")
plt.axis("off")
plt.show()

#Measurements
noise_after = np.std(nlm_filter - image)

nlm_contrast = np.mean(nlm_filter[40:80, 40:80]) - np.mean(nlm_filter[120:160, 40:80])

mse_nlm = np.mean((image - nlm_filter)**2)

ssim_nlm = ssim(image, nlm_filter, data_range=1)

print("NLM error standard deviation (graininess):", noise_after)
print("NLM contrast:", nlm_contrast)
print("NLM MSE:", mse_nlm)
print("NLM SSIM:", ssim_nlm)


#Compare all five denoising methods using graphs

filters = ["Mean", "Median", "Gaussian", "Diffusion", "NLM"]

error_std = [np.std(mean_filter - image),
             np.std(Median_filter - image),
             np.std(Gaussian_filter - image),
             np.std(diffusion_filter - image),
             np.std(nlm_filter - image)]

contrast = [mean_contrast, median_contrast, Gaussian_contrast,
            diffusion_contrast, nlm_contrast]

mse = [mse_mean, mse_median, mse_gaussian,
       mse_diffusion, mse_nlm]

ssim_values = [ssim_mean, ssim_median, ssim_gaussian,
               ssim_diffusion, ssim_nlm]


# Graph 1: Error standard deviation
plt.figure()
plt.bar(filters, error_std)
plt.title("Error Standard Deviation (" + noise_model + " noise)")
plt.ylabel("Standard Deviation")
plt.xlabel("Denoising Method")
plt.show()


# Graph 2: Contrast
plt.figure()
plt.bar(filters, contrast)
plt.axhline(y=0.7, linestyle="--", label="Original contrast")
plt.title("Contrast Preservation (" + noise_model + " noise)")
plt.ylabel("Contrast")
plt.xlabel("Denoising Method")
plt.legend()
plt.show()


# Graph 3: Mean squared error
plt.figure()
plt.bar(filters, mse)
plt.title("Mean Squared Error (MSE) (" + noise_model + " noise)")
plt.ylabel("MSE")
plt.xlabel("Denoising Method")
plt.show()


# Graph 4: Structural similarity
plt.figure()
plt.bar(filters, ssim_values)
plt.title("Structural Similarity (SSIM) (" + noise_model + " noise)")
plt.ylabel("SSIM")
plt.xlabel("Denoising Method")
plt.show()


print("Graph 1: Lower is better (less variation in residual errors)")
print("Graph 2: Closer to 0.70 is better (preserving original contrast)")
print("Graph 3: Lower is better (less overall pixel error)")
print("Graph 4: Higher is better (better structural similarity)")


#Error bars

def contrast(img):
    return np.mean(img[40:80, 40:80]) - np.mean(img[120:160, 40:80])

#Repeat the experiment with many different noise patterns
print("\nRepeating with many noise seeds...")

#runs all five filters on a noisy image (plus the noisy image itself as a baseline)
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

    #new noise pattern each run; the clean image stays the same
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
        
