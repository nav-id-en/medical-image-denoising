import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import math

def calculate_snr(original_image, noisy_image):

    noise_image = +noisy_image - original_image

    signal_variance = np.var(original_image)
    noise_variance = np.var(noise_image)

    if noise_variance == 0:
        return float('inf')
    snr_dB = 10 * math.log10(signal_variance / noise_variance)

    return snr_dB


def gaussian_kernel(size, sigma):

    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2

    for x in range(size):
        for y in range(size):
            diff = (x - center) ** 2 + (y - center) ** 2
            kernel[x, y] = np.exp(-diff / (2 * sigma ** 2))

    kernel /= np.sum(kernel)
    return kernel

def gaussian_filter(image, kernel_size, sigma):

    kernel = gaussian_kernel(kernel_size, sigma)

    pad_size = kernel_size // 2
    padded_image = np.pad(image, pad_size, mode='constant', constant_values=0)

    filtered_image = np.zeros_like(image, dtype=np.float32)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[i:i + kernel_size, j:j + kernel_size]
            filtered_image[i, j] = np.sum(region * kernel)

    return filtered_image.astype(np.uint8)



image_path = "noisy_spine.jpg"
noisy_image = np.array(Image.open(image_path).convert('L'))

image_path = "spine_MRI_image.jpg"
original_image = np.array(Image.open(image_path).convert('L'))
# Reduce kernel size
kernel_size = 5  # Smaller kernel size
sigma = 1.0
filtered_image = gaussian_filter(noisy_image, kernel_size, sigma)

# Calculate SNR for noisy and filtered images
snr_noisy = calculate_snr(original_image, noisy_image)
snr_filtered = calculate_snr(original_image, filtered_image)

print(f"SNR for noisy image: {snr_noisy} dB")
print(f"SNR for filtered image: {snr_filtered} dB")

# Display images
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.title(f"Noisy Image SNR: {snr_noisy:.2f} dB")
plt.imshow(noisy_image, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title(f"Filtered Image SNR: {snr_filtered:.2f} dB")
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