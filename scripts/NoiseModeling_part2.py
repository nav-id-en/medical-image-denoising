import matplotlib.pyplot as plt
import numpy as np


def noise(a, L, type):
    if type == "uniform":
        return np.random.uniform(-a, a, L)
    elif type == "normal":
        return np.random.normal(0, a**2, L)
    else:
        raise ValueError("Invalid type")

# Generate noise samples
L = 1000
noise_uniform = noise(0.2, L, "uniform")
noise_normal = noise(0.2, L, "normal")

# Compute cumulative averages
N1 = np.cumsum(noise_uniform) / np.arange(1, L + 1)
N2 = np.cumsum(noise_normal) / np.arange(1, L + 1)



# Plotting
plt.figure(figsize=(12, 6))


plt.subplot(1, 2, 1)
plt.plot(range(1, L + 1), N1, color='blue')
plt.axhline(0, color='red', linestyle='--', label='Mean = 0')
plt.xlabel('Number of Samples')
plt.ylabel('Average Mean')
plt.title('Average Mean of Uniform Noise')
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(range(1, L + 1), N2, color='green')
plt.axhline(0, color='red', linestyle='--', label='Mean = 0')
plt.xlabel('Number of Samples')
plt.ylabel('Average Mean')
plt.title('Average Mean of Normal Noise')
plt.legend()


plt.tight_layout()
plt.show()
