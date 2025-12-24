import matplotlib.pyplot as plt
import numpy as np

def noise(a, L, type):
    if type == "uniform":
        return np.random.uniform(-a, a, L)
    elif type == "normal":
        return np.random.normal(0, a**2, L)
    else:
        raise ValueError("Invalid type")
noise_uniform = noise (0.2, 10000, "uniform")
noise_normal = noise (0.2, 10000, "normal")


plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.hist(noise_uniform, bins=30, alpha=0.7, color='blue', edgecolor='black')

plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Histogram of noise_uniform')

plt.subplot(1, 2, 2)
plt.hist(noise_normal, bins=30, alpha=0.7, color='blue', edgecolor='black')

plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Histogram of noise_normal')

# Show the plot
plt.show()