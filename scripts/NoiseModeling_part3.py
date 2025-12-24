import matplotlib.pyplot as plt
import numpy as np


def noise(a, L, type):
    if type == "uniform":
        return np.random.uniform(-a, a, L)
    elif type == "normal":
        return np.random.normal(0, a, L)
    else:
        raise ValueError("Invalid type")


L = 10000
noise_uniform = noise(0.2, L, "uniform")
noise_normal = noise(0.2, L, "normal")


N1 = np.cumsum(noise_uniform**2) / np.arange(1, L + 1)
N2 = np.cumsum(noise_normal**2) / np.arange(1, L + 1)

plt.figure(figsize=(12, 6))


plt.subplot(1, 2, 1)
plt.plot(range(1, L + 1), N1, color='blue')

plt.xlabel('Number of Samples')
plt.ylabel('Energy')
plt.title('Energy of Uniform Noise')
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(range(1, L + 1), N2, color='green')
plt.xlabel('Number of Samples')
plt.ylabel('Energy')
plt.title('Energy of Normal Noise')
plt.legend()


plt.tight_layout()
plt.show()
