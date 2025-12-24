import numpy as np
from scipy import fftpack
from PIL import Image
import matplotlib.pyplot as plt

def apply_filter(image, filter_type="LPF"):
    image_array = np.array(image.convert("L"))
    f_transform = fftpack.fft2(image_array)
    f_transform_shifted = fftpack.fftshift(f_transform)
    rows, cols = image_array.shape
    crow, ccol = rows // 2, cols // 2
    if filter_type == "LPF":
        r = 30
        Y, X = np.ogrid[-crow:rows - crow, -ccol:cols - ccol]
        mask = np.exp(-(X**2 + Y**2) / (2 * (r**2)))
    elif filter_type == "HPF":
        r = 30
        Y, X = np.ogrid[-crow:rows - crow, -ccol:cols - ccol]
        mask = 1 - np.exp(-(X**2 + Y**2) / (2 * (r**2)))
    else:
        raise ValueError("Invalid filter_type. Use 'LPF' or 'HPF'.")

    f_transform_filtered = f_transform_shifted * mask
    f_ishift = fftpack.ifftshift(f_transform_filtered)
    filtered_image = fftpack.ifft2(f_ishift).real

    min_val = np.min(filtered_image)
    max_val = np.max(filtered_image)
    if max_val > min_val:
        filtered_image = ((filtered_image - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    else:
        filtered_image = np.full_like(filtered_image, 127, dtype=np.uint8)
    return Image.fromarray(filtered_image)
def HPF(image, R_threshold):

    image_array = np.array(image)

    if len(image_array.shape) == 3:
        image_array = image_array[:, :, 0]

    rows, cols = image_array.shape
    center_row, center_col = rows // 2, cols // 2

    dft = np.fft.fft2(image_array)
    dft_shift = np.fft.fftshift(dft)

    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt((x - center_col)**2 + (y - center_row)**2)
    mask = distance > R_threshold
    filtered_dft_shift = dft_shift * mask

    filtered_dft = np.fft.ifftshift(filtered_dft_shift)
    filtered_image = np.fft.ifft2(filtered_dft)
    filtered_image = np.abs(filtered_image)

    return filtered_image

def LPF(image, R_threshold):
    """
    Low-Pass Filter to remove high frequencies in the image.
    """
    # Convert the image to a NumPy array
    image_array = np.array(image)

    # Ensure it's grayscale (2D array)
    if len(image_array.shape) == 3:
        image_array = image_array[:, :, 0]  # Take one channel if RGB

    # Get image dimensions
    rows, cols = image_array.shape
    center_row, center_col = rows // 2, cols // 2

    # FFT and shift
    dft = np.fft.fft2(image_array)
    dft_shift = np.fft.fftshift(dft)

    # Create a low-pass filter mask
    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt((x - center_col)**2 + (y - center_row)**2)
    mask = distance <= R_threshold

    # Apply the mask
    filtered_dft_shift = dft_shift * mask

    # Inverse FFT
    filtered_dft = np.fft.ifftshift(filtered_dft_shift)
    filtered_image = np.fft.ifft2(filtered_dft)
    filtered_image = np.abs(filtered_image)

    return filtered_image


image = Image.open("pic1.jpg")


LPF_filtered_image_gaussian = apply_filter(image, filter_type="LPF")
HPF_filtered_image_gaussian = apply_filter(image, filter_type="HPF")

R_Th = 30
LPF_filtered_image_R = LPF(image, 30)
HPF_filtered_image_R = HPF(image, 30)

plt.figure(figsize=(12, 6))
plt.subplot(2, 2, 1)
plt.imshow(LPF_filtered_image_R, cmap='gray')
plt.title(f"Low Pass Filtered Image (frequencies inside circle with R ={R_Th}")
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(HPF_filtered_image_R, cmap='gray')
plt.title(f"High Pass Filtered Image (frequencies outside circle with R ={R_Th}")
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(LPF_filtered_image_gaussian, cmap='gray')
plt.title('Low Pass Filtered Image (gaussian)')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(HPF_filtered_image_gaussian, cmap='gray')
plt.title('High Pass Filtered Image(gaussian')
plt.axis('off')

plt.show()

