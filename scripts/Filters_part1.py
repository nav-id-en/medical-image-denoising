import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def mean_filter(image, kernel_size):

    pad_size = kernel_size // 2
    padded_image = np.pad(image, pad_size, mode='constant', constant_values=0)

    filtered_image = np.zeros_like(image, dtype=np.float32)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[i:i + kernel_size, j:j + kernel_size]
            filtered_image[i, j] = np.mean(region)

    return filtered_image.astype(np.uint8)


image = np.array(Image.open("noisy_image_50.jpg").convert('L'))  # Convert to grayscale and NumPy array

# Apply the mean filter
kernel_size = 6  # Example: 3x3 kernel
filtered_image = mean_filter(image, kernel_size)

# Display the original and filtered images
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title('Original Image')
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title(f'Mean Filtered Image (Kernel Size: {kernel_size}x{kernel_size})')
plt.imshow(filtered_image, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
