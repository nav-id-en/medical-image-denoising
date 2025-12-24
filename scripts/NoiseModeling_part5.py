import matplotlib.pyplot as plt
import numpy as np


def noise(a, L, type):
    if type == "uniform":
        return np.random.uniform(-a, a, L)
    elif type == "normal":
        return np.random.normal(0, a, L)
    else:
        raise ValueError("Invalid type")
def Energy(signal):
    L = len(signal)
    energy = sum(signal**2) / L
    return energy

freq_sampling = 300
tmin =0
tmax =2
t = np.linspace(tmin, tmax, (tmax-tmin)*freq_sampling)
f0 = 1
x = np.sin(2 * np.pi * f0 * t)

L = (tmax-tmin)*freq_sampling
a = 2
noise_uniform = noise(a, L, "uniform")
noise_normal = noise(a, L, "normal")

xN1 = x + noise_uniform
xN2 = x + noise_normal


print("Energy of original signal equals to :" ,Energy(x))
print("Energy of uniform noise equals to :" , Energy(noise_uniform))
print("Energy of normal noise equals to :" , Energy(noise_normal))
print("Energy of noisy signal with uniform noise equals to :" , Energy(xN1))
print("Energy of noisy signal with normal noise equals to :" , Energy(xN2))

SNR_NormalNoise = Energy(x) / Energy(noise_normal)
SNR_UniformNoise = Energy(x) / Energy(noise_uniform)

print("SNR for UniformNoise equals to :" , SNR_UniformNoise)
print("SNR for NormalNoise equals to :" , SNR_NormalNoise)


plt.figure(figsize=(12, 6))

plt.subplot(2, 1, 1)
plt.plot(t, xN1, linestyle='-', color='b')
plt.xlabel('t')
plt.ylabel('xN1(t)')
plt.title('signal with uniform noise')
plt.legend()


plt.subplot(2, 1, 2)
plt.plot(t, xN2, linestyle='-', color='b')
plt.xlabel('t')
plt.ylabel('xN2(t)')
plt.title('signal with normal noise')
plt.legend()



plt.tight_layout()
plt.show()
