# Engineering Mathematics Project: Image Processing & Noise Filtering

A comprehensive implementation of noise modeling and filtering techniques for medical image processing, developed as part of an Engineering Mathematics coursework.

## 🎯 Project Overview

This project explores fundamental concepts in digital image processing, focusing on noise characterization and advanced filtering algorithms for medical imaging applications. The implementation demonstrates practical applications of mathematical concepts including statistical noise modeling, convolution operations, and adaptive signal processing.

## 🔬 Core Features

### Noise Modeling & Analysis
- **Statistical Noise Generation**: Implementation of uniform and Gaussian noise models
- **Noise Characterization**: Histogram analysis and statistical properties evaluation
- **Medical Image Corruption**: Realistic noise simulation on MRI and medical imagery

### Filtering Algorithms
- **Mean Filtering**: Basic spatial domain noise reduction
- **Gaussian Filtering**: Frequency domain smoothing techniques  
- **Bilateral Filtering**: Edge-preserving noise reduction
- **Adaptive Filtering**: SGD-based adaptive noise suppression

### Performance Evaluation
- **PSNR (Peak Signal-to-Noise Ratio)**: Quantitative image quality assessment
- **SNR (Signal-to-Noise Ratio)**: Signal quality measurement
- **Visual Quality Metrics**: Comparative analysis tools

## 📁 Project Structure

```
├── scripts/                    # Core implementation files
│   ├── NoiseModeling_*.py     # Noise generation and analysis
│   ├── Filters_*.py           # Various filtering implementations
│   ├── Adaptive_filter.py     # Advanced adaptive filtering
│   └── *.jpg                  # Test images and datasets
├── images/                    # Code screenshots and documentation
└── *.pdf                      # Project reports and documentation
```

## 🚀 Quick Start

### Prerequisites
```bash
pip install numpy matplotlib pillow scipy
```

### Basic Usage
```python
# Noise modeling example
from scripts.NoiseModeling_part1 import noise
uniform_noise = noise(0.2, 10000, "uniform")
gaussian_noise = noise(0.2, 10000, "normal")

# Apply filtering
from scripts.Filters_part1 import mean_filter
filtered_image = mean_filter(noisy_image, kernel_size=5)
```

## 🧮 Mathematical Foundation

The project implements key mathematical concepts:

- **Convolution Operations**: Spatial domain filtering using 2D convolution
- **Statistical Analysis**: Noise characterization using probability distributions
- **Optimization Theory**: Gradient descent for adaptive filter design
- **Signal Processing**: Frequency domain analysis and filtering

## 📊 Results & Performance

The implemented algorithms demonstrate effective noise reduction while preserving image quality:
- Mean filters provide basic smoothing with computational efficiency
- Bilateral filters maintain edge information while reducing noise
- Adaptive filters show superior performance on medical imagery

## 🔧 Technical Implementation

### Key Algorithms
- **Adaptive SGD Filter**: Custom implementation with learning rate optimization
- **Multi-scale Analysis**: Various kernel sizes for different noise characteristics
- **Performance Metrics**: Comprehensive evaluation using SNR/PSNR calculations

### Medical Image Processing
Specialized handling for:
- MRI spine imagery
- Tumor detection preprocessing
- Noise-robust medical image analysis

## 📈 Applications

- **Medical Imaging**: Preprocessing for diagnostic imaging systems
- **Computer Vision**: Noise reduction in image processing pipelines
- **Signal Processing**: General-purpose adaptive filtering techniques

## 🎓 Academic Context

This project demonstrates practical applications of engineering mathematics in:
- Digital signal processing theory
- Statistical analysis and modeling
- Optimization and adaptive systems
- Medical image processing techniques

---

*Developed as part of Engineering Mathematics coursework, showcasing the intersection of mathematical theory and practical image processing applications.*