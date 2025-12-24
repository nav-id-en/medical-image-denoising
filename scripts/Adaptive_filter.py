from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
import math


# Load the noisy image
image_path = "spine_MRI_image.jpg"
noisy_image = Image.open(image_path).convert("L")

image_path = "spine_MRI_image.jpg"
original_image = Image.open(image_path).convert("L")

noisy_image_array = np.array(noisy_image)


def adaptive_filter_sgd(image, kernel_size=3, learning_rate=0.01, iterations=5):

    kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)
    denoised_image = image.copy()

    for _ in range(iterations):
        filtered_image = convolve2d(denoised_image, kernel, mode='same', boundary='symm')
        error = denoised_image - filtered_image
        kernel_gradient = convolve2d(error, denoised_image, mode='valid')
        kernel += learning_rate * kernel_gradient
        kernel /= kernel.sum()

    denoised_image = convolve2d(image, kernel, mode='same', boundary='symm')
    return denoised_image


def calculate_snr(original_image, noisy_image):

    noise_image = +noisy_image - original_image

    signal_variance = np.var(original_image)
    noise_variance = np.var(noise_image)

    if noise_variance == 0:
        return float('inf')
    snr_dB = 10 * math.log10(signal_variance / noise_variance)

    return snr_dB

def calculate_psnr(original_image_, noisy_image_):

    original_image = np.array(original_image_)
    noisy_image = np.array(noisy_image_)

    original_image = original_image.astype(np.float32)
    noisy_image = noisy_image.astype(np.float32)

    mse = np.mean((original_image - noisy_image) ** 2)

    if mse == 0:
        return float('inf')

    max_pixel_value = 255.0
    psnr_value = 20 * np.log10(max_pixel_value / np.sqrt(mse))
    return psnr_value


denoised_image = adaptive_filter_sgd(noisy_image_array, kernel_size=5, learning_rate=0.01, iterations=10)


snr_value = calculate_snr(original_image, denoised_image)
psnr_value = calculate_psnr(original_image, denoised_image)


plt.figure(figsize=(10, 5))


plt.subplot(1, 2, 1)
plt.imshow(noisy_image_array, cmap="gray")
plt.title("Noisy Image")
plt.axis("off")


plt.subplot(1, 2, 2)
plt.imshow(denoised_image, cmap="gray")
plt.title(f"Denoised Image\nSNR: {snr_value:.2f} dB, PSNR: {psnr_value:.2f} dB")
plt.axis("off")

plt.tight_layout()
plt.show()
