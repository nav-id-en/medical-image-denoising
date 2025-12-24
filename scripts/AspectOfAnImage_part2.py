from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def normalize_image(image):
    min_val = np.min(image)
    max_val = np.max(image)
    if max_val > min_val:
        return ((image - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    return np.full_like(image, 127, dtype=np.uint8)


def compute_magnitude_phase(image):
    f_transform = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift)
    phase = np.angle(f_shift)
    return magnitude, phase


# Load and resize images
target_size = (512, 512)  # Define a uniform size for the images
image2 = np.array(Image.open("pic2.jpg").convert("L").resize(target_size))
image3 = np.array(Image.open("pic3.jpg").convert("L").resize(target_size))

# Compute magnitude and phase
magnitude2, phase2 = compute_magnitude_phase(image2)
magnitude3, phase3 = compute_magnitude_phase(image3)

plt.figure(figsize=(12, 6))
plt.subplot(2, 2, 1)
plt.imshow(np.log(1 + magnitude2), cmap="gray")
plt.title("magnitude pic2")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(phase2, cmap="gray")
plt.title("phase pic2")
plt.axis("off")


plt.subplot(2, 2, 3)
plt.imshow(np.log(1 + magnitude3), cmap="gray")
plt.title("magnitude pic3")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(phase3, cmap="gray")
plt.title("phase pic3")
plt.axis("off")

combined1 = np.fft.ifft2(np.fft.ifftshift(magnitude2 * np.exp(1j * phase3))).real
combined2 = np.fft.ifft2(np.fft.ifftshift(magnitude3 * np.exp(1j * phase2))).real

combined1 = normalize_image(combined1)  #magnitude2 + phase3
combined2 = normalize_image(combined2)  #magnitude3 + phase2

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(combined1, cmap="gray")
plt.title("Image 2 Magnitude + Image 3 Phase")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(combined2, cmap="gray")
plt.title("Image 3 Magnitude + Image 2 Phase")
plt.axis("off")
plt.show()
