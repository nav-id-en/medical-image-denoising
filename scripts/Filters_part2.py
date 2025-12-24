import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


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



image_path = "noisy_tumor.jpg"
image = np.array(Image.open(image_path).convert('L'))


kernel_size = 5
sigma = 1.0
filtered_image = gaussian_filter(image, kernel_size, sigma)


plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title('Original Image')
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title(f'Gaussian Filtered Image (Kernel Size: {kernel_size}x{kernel_size}, Sigma: {sigma})')
plt.imshow(filtered_image, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
