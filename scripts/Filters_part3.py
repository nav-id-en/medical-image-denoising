import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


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
image = np.array(Image.open(image_path).convert('L'))


kernel_size = 5
sigma_spatial = 2.0
sigma_intensity = 50.0
filtered_image = bilateral_filter(image, kernel_size, sigma_spatial, sigma_intensity)


plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title('Original Image')
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title(f'Bilateral Filtered Image (Kernel: {kernel_size}x{kernel_size})')
plt.imshow(filtered_image, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
