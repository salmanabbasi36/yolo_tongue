# PyTorch and YOLO Comprehensive Guide

A comprehensive educational guide progressing from PyTorch basics to advanced YOLO implementations for tongue detection.

## 📚 Overview

This repository contains a complete guide that covers:

1. **PyTorch Fundamentals** - From tensors to neural networks
2. **PyTorch Intermediate** - Training loops, optimization, and loss functions
3. **PyTorch Advanced** - Custom datasets, transfer learning, and mixed precision
4. **YOLO Evolution** - Understanding YOLO v1 through v11
5. **YOLO Implementations** - Detailed code for all YOLO versions
6. **Practical Application** - Tongue detection using the Kaggle tongue images dataset

## 📖 Documentation

### Main Guide
- **[PYTORCH_YOLO_GUIDE.md](PYTORCH_YOLO_GUIDE.md)** - Comprehensive guide with theory and code examples

### Code Examples
- **[pytorch_basics.py](pytorch_basics.py)** - PyTorch fundamentals with runnable examples
- **[train_tongue_detector.py](train_tongue_detector.py)** - Complete training pipeline for tongue detection
- **[inference_tongue_detector.py](inference_tongue_detector.py)** - Inference and evaluation tools

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/salmanabbasi36/yolo_tongue.git
cd yolo_tongue

# Install dependencies
pip install -r requirements.txt
```

### Running PyTorch Basics

```bash
# Run PyTorch examples
python pytorch_basics.py
```

This will demonstrate:
- Tensor creation and operations
- Automatic differentiation (Autograd)
- Simple neural networks
- GPU acceleration

### Training Tongue Detector

```bash
# Download dataset and train YOLO v11 nano
python train_tongue_detector.py --model yolo11n.pt --epochs 50

# Train YOLO v8 small
python train_tongue_detector.py --model yolov8s.pt --epochs 100

# Train all YOLO versions and compare
python train_tongue_detector.py --all --epochs 50

# Only prepare dataset without training
python train_tongue_detector.py --prepare-only
```

### Running Inference

```bash
# Run inference demo
python inference_tongue_detector.py

# Or use in your code:
from inference_tongue_detector import TongueDetectionInference

detector = TongueDetectionInference('path/to/model.pt')
result = detector.detect_tongue('image.jpg')
detector.visualize_detection('image.jpg', 'output.jpg')
```

## 📋 Contents

### 1. PyTorch Basics
- **Tensors**: Creation, operations, reshaping
- **Autograd**: Automatic differentiation for backpropagation
- **Neural Networks**: Building blocks with `torch.nn`
- **GPU Acceleration**: Moving computations to CUDA devices

### 2. PyTorch Intermediate
- **Loss Functions**: MSE, Cross-Entropy, BCE
- **Optimizers**: SGD, Adam, AdamW, RMSprop
- **Training Loops**: Complete training and validation pipelines
- **Model Persistence**: Saving and loading models

### 3. PyTorch Advanced
- **Custom Datasets**: Creating data loaders with `torch.utils.data`
- **Custom Layers**: Building custom neural network modules
- **Learning Rate Scheduling**: StepLR, ReduceLROnPlateau, Cosine Annealing
- **Data Augmentation**: Image transformations for better generalization
- **Transfer Learning**: Fine-tuning pre-trained models
- **Mixed Precision Training**: Faster training with AMP

### 4. YOLO Evolution (v1 to v11)

#### YOLO v1 (2016)
- First real-time object detector
- Grid-based approach (7×7 grid)
- Direct bounding box prediction

#### YOLO v2/YOLO9000 (2016)
- Batch normalization
- Anchor boxes
- Multi-scale training
- Better, faster, stronger

#### YOLO v3 (2018)
- Multi-scale predictions (3 scales)
- Feature Pyramid Network
- Better small object detection
- Darknet-53 backbone

#### YOLO v4 (2020)
- CSPDarknet53 backbone
- SPP (Spatial Pyramid Pooling)
- PANet (Path Aggregation Network)
- Bag of freebies and specials

#### YOLO v5 (2020)
- PyTorch implementation (Ultralytics)
- Focus layer
- CSP connections
- Auto-anchor optimization
- Production-ready

#### YOLO v6 (2022)
- Industrial applications focus
- Hardware-aware design
- Efficient RepVGG backbone

#### YOLO v7 (2022)
- Trainable bag-of-freebies
- E-ELAN architecture
- State-of-the-art speed/accuracy trade-off

#### YOLO v8 (2023)
- Anchor-free detection
- New C2f module
- Improved loss functions
- Multi-task support (detection, segmentation, classification)

#### YOLO v9 (2024)
- Programmable Gradient Information (PGI)
- GELAN architecture
- Addresses information bottleneck

#### YOLO v10 (2024)
- NMS-free training
- Consistent dual assignments
- Efficiency-driven design

#### YOLO v11 (2024) - Latest
- Enhanced architecture
- State-of-the-art performance
- Improved training strategies

### 5. Tongue Detection Application

Using the **Kaggle Tongue Images Dataset** (`muhammad151/tongue-images`):

**Features:**
- Automated dataset download via `kagglehub`
- YOLO format data preparation
- Training scripts for all YOLO versions
- Comprehensive evaluation metrics
- Real-time webcam detection
- Video processing capabilities

**Training Pipeline:**
1. Download tongue images dataset
2. Organize in YOLO format
3. Train selected YOLO model(s)
4. Validate and evaluate performance
5. Export to ONNX for deployment

**Inference Capabilities:**
- Single image detection
- Batch processing
- Real-time webcam detection
- Video file processing
- Feature extraction
- Performance benchmarking

## 📊 Model Comparison

Train and compare different YOLO versions:

```python
from train_tongue_detector import train_all_yolo_versions

# Train and compare all versions
results = train_all_yolo_versions(epochs=100)

# Results will show:
# - mAP@50
# - mAP@50-95
# - Precision
# - Recall
# - Inference speed (FPS)
```

## 🎯 Use Cases

1. **Learning PyTorch**: Step-by-step progression from basics to advanced
2. **Understanding YOLO**: Complete evolution from v1 to v11
3. **Medical Applications**: Tongue diagnosis and health monitoring
4. **Computer Vision Projects**: Object detection template
5. **Research**: Baseline for tongue image analysis

## 📁 Project Structure

```
yolo_tongue/
├── README.md                        # This file
├── PYTORCH_YOLO_GUIDE.md           # Comprehensive guide
├── requirements.txt                 # Python dependencies
├── pytorch_basics.py               # PyTorch fundamentals
├── train_tongue_detector.py        # Training pipeline
├── inference_tongue_detector.py    # Inference and evaluation
└── tongue_yolo_dataset/            # Created during training
    ├── data.yaml                   # Dataset configuration
    ├── images/                     # Images
    │   ├── train/
    │   └── val/
    └── labels/                     # Annotations
        ├── train/
        └── val/
```

## 🔧 Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (optional, for GPU acceleration)
- See `requirements.txt` for complete list

## 📈 Training Tips

1. **Start Small**: Begin with `yolo11n.pt` (nano) for quick experiments
2. **Use GPU**: Significantly faster training with CUDA
3. **Adjust Batch Size**: Based on your GPU memory (reduce if OOM)
4. **Data Augmentation**: Enabled by default in Ultralytics YOLO
5. **Early Stopping**: Use `patience` parameter to prevent overfitting
6. **Learning Rate**: Start with `lr0=0.01` and use cosine annealing

## 🎓 Learning Path

**Beginner:**
1. Read PyTorch Basics section
2. Run `pytorch_basics.py`
3. Understand tensor operations and autograd

**Intermediate:**
1. Study training loops and optimization
2. Learn about loss functions
3. Explore data augmentation

**Advanced:**
1. Deep dive into YOLO architectures
2. Understand multi-scale predictions
3. Compare different YOLO versions

**Expert:**
1. Implement custom YOLO modifications
2. Optimize for specific hardware
3. Deploy models in production

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional YOLO variants
- More PyTorch examples
- Enhanced tongue detection features
- Performance optimizations
- Documentation improvements

## 📝 License

This project is for educational purposes. Please cite original YOLO papers when using the implementations.

## 🙏 Acknowledgments

- **YOLO Authors**: Joseph Redmon, Ali Farhadi, and subsequent researchers
- **Ultralytics**: For YOLO v5, v8, and v11 implementations
- **Kaggle**: For the tongue images dataset by muhammad151
- **PyTorch Team**: For the excellent deep learning framework

## 📚 References

- [YOLO v1 Paper](https://arxiv.org/abs/1506.02640) - You Only Look Once: Unified, Real-Time Object Detection
- [YOLO v2 Paper](https://arxiv.org/abs/1612.08242) - YOLO9000: Better, Faster, Stronger
- [YOLO v3 Paper](https://arxiv.org/abs/1804.02767) - YOLOv3: An Incremental Improvement
- [YOLO v4 Paper](https://arxiv.org/abs/2004.10934) - YOLOv4: Optimal Speed and Accuracy
- [Ultralytics YOLO](https://docs.ultralytics.com/) - Official documentation
- [PyTorch Documentation](https://pytorch.org/docs/) - Official PyTorch docs

## 💬 Support

For questions or issues:
1. Check the comprehensive guide in `PYTORCH_YOLO_GUIDE.md`
2. Review code examples and comments
3. Open an issue on GitHub

---

**Happy Learning! 🚀**