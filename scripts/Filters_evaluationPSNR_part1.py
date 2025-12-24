import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import math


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

def calculate_snr(original_image, noisy_image):

    noise_image = +noisy_image - original_image

    signal_variance = np.var(original_image)
    noise_variance = np.var(noise_image)

    if noise_variance == 0:
        return float('inf')
    snr_dB = 10 * math.log10(signal_variance / noise_variance)

    return snr_dB

def gaussian(x, sigma):

    return np.exp(-0.5 * (x / sigma) ** 2)


def bilateral_filter(image, kernel_size, sigma_spatial, sigma_intensity):

    pad_size = kernel_size // 2
    padded_image = np.pad(image, pad_size, mode='constant', constant_values=0)

    filtered_image = np.zeros_like(image, dtype=np.float32)

    spatial_weights = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    for i in range(kernel_size):
        for j in range(kernel_size):
            x, y = i - pad_size, j - pad_size
            spatial_weights[i, j] = gaussian(np.sqrt(x ** 2 + y ** 2), sigma_spatial)
    # Apply the bilateral filter
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[i:i + kernel_size, j:j + kernel_size]
            intensity_weights = gaussian(region - image[i, j], sigma_intensity)
            combined_weights = spatial_weights * intensity_weights
            combined_weights /= np.sum(combined_weights)
            filtered_image[i, j] = np.sum(region * combined_weights)
    return filtered_image.astype(np.uint8)


image_path = "noisy_tumor.jpg"
noisy_image = np.array(Image.open(image_path).convert('L'))

image_path = "tumor_original.jpg"
original_image = np.array(Image.open(image_path).convert('L'))
# Reduce kernel size
kernel_size = 5
sigma_spatial = 2
sigma_intensity = 40

filtered_image = bilateral_filter(noisy_image, kernel_size, sigma_spatial, sigma_intensity)

# Calculate SNR for noisy and filtered images
psnr_noisy = calculate_psnr(original_image, noisy_image)
psnr_filtered = calculate_psnr(original_image, filtered_image)

print(f"SNR for noisy image: {psnr_noisy} dB")
print(f"SNR for filtered image: {psnr_filtered} dB")

# Display images
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.title(f"Noisy Image PSNR: {psnr_noisy:.2f} dB")
plt.imshow(noisy_image, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title(f"Filtered Image PSNR: {psnr_filtered:.2f} dB")
plt.imshow(filtered_image, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("Original Image")
plt.imshow(original_image, cmap='gray')
plt.axis('off')

plt.tight_layout()




noise_image_noisy = noisy_image - original_image
noise_image_filtered = filtered_image - original_image

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Noise in Noisy Image")
plt.imshow(noise_image_noisy, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Noise in Filtered Image")
plt.imshow(noise_image_filtered, cmap='gray')
plt.axis('off')

plt.show()