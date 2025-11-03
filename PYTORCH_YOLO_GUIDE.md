# Comprehensive PyTorch and YOLO Guide

## Table of Contents
1. [PyTorch Basics](#pytorch-basics)
2. [PyTorch Intermediate](#pytorch-intermediate)
3. [PyTorch Advanced](#pytorch-advanced)
4. [YOLO Evolution](#yolo-evolution)
5. [YOLO Implementations](#yolo-implementations)
6. [Tongue Detection with YOLO](#tongue-detection-with-yolo)

---

# PyTorch Basics

## 1.1 Introduction to PyTorch

PyTorch is an open-source machine learning framework developed by Facebook's AI Research lab. It's widely used for deep learning applications due to its dynamic computational graph and intuitive Python interface.

## 1.2 Tensors

Tensors are the fundamental data structure in PyTorch, similar to NumPy arrays but with GPU acceleration support.

### Creating Tensors

```python
import torch

# Create a tensor from a list
tensor_1d = torch.tensor([1, 2, 3, 4, 5])
print("1D Tensor:", tensor_1d)

# Create a 2D tensor
tensor_2d = torch.tensor([[1, 2, 3], [4, 5, 6]])
print("2D Tensor:\n", tensor_2d)

# Create tensors with specific values
zeros = torch.zeros(3, 3)
ones = torch.ones(2, 4)
random_tensor = torch.randn(2, 3)  # Random values from normal distribution

print("Zeros:\n", zeros)
print("Ones:\n", ones)
print("Random:\n", random_tensor)

# Create tensor with specific data type
float_tensor = torch.tensor([1, 2, 3], dtype=torch.float32)
int_tensor = torch.tensor([1.5, 2.5, 3.5], dtype=torch.int32)
```

### Tensor Operations

```python
# Basic arithmetic operations
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

# Element-wise operations
addition = a + b
subtraction = a - b
multiplication = a * b
division = a / b

print("Addition:", addition)
print("Multiplication:", multiplication)

# Matrix operations
matrix_a = torch.randn(3, 4)
matrix_b = torch.randn(4, 2)
matrix_product = torch.mm(matrix_a, matrix_b)  # Matrix multiplication
print("Matrix Product Shape:", matrix_product.shape)

# Reshaping tensors
original = torch.randn(2, 3, 4)
reshaped = original.view(6, 4)  # Reshape to (6, 4)
flattened = original.view(-1)   # Flatten to 1D
print("Reshaped:", reshaped.shape)
print("Flattened:", flattened.shape)
```

### Moving Tensors to GPU

```python
# Check if CUDA is available
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("CUDA is available!")
else:
    device = torch.device("cpu")
    print("CUDA is not available, using CPU")

# Create tensor and move to device
tensor = torch.randn(3, 3)
tensor_gpu = tensor.to(device)
print("Tensor device:", tensor_gpu.device)

# Perform operations on GPU
if torch.cuda.is_available():
    a_gpu = torch.randn(1000, 1000).to(device)
    b_gpu = torch.randn(1000, 1000).to(device)
    c_gpu = torch.mm(a_gpu, b_gpu)
    c_cpu = c_gpu.to("cpu")  # Move back to CPU
```

## 1.3 Autograd - Automatic Differentiation

Autograd is PyTorch's automatic differentiation engine that powers neural network training.

```python
# Simple autograd example
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2 + 3 * x + 1

# Compute gradients
y.backward()
print("dy/dx at x=2:", x.grad)  # Should be 2*x + 3 = 7

# Multiple inputs
x1 = torch.tensor([1.0], requires_grad=True)
x2 = torch.tensor([2.0], requires_grad=True)
z = x1 ** 2 + x2 ** 3

z.backward()
print("dz/dx1:", x1.grad)  # 2*x1 = 2
print("dz/dx2:", x2.grad)  # 3*x2^2 = 12

# Gradient accumulation example
x = torch.tensor([1.0], requires_grad=True)
for i in range(3):
    y = x ** 2
    y.backward()
    print(f"Iteration {i+1}, gradient:", x.grad)
    x.grad.zero_()  # Reset gradients
```

## 1.4 Building Simple Neural Networks

```python
import torch.nn as nn
import torch.nn.functional as F

# Simple linear layer
linear = nn.Linear(in_features=10, out_features=5)
input_tensor = torch.randn(32, 10)  # Batch of 32 samples
output = linear(input_tensor)
print("Output shape:", output.shape)  # (32, 5)

# Simple neural network
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(784, 128)  # Input layer
        self.fc2 = nn.Linear(128, 64)   # Hidden layer
        self.fc3 = nn.Linear(64, 10)    # Output layer
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Create and use the network
model = SimpleNet()
input_data = torch.randn(1, 784)  # Simulated flattened 28x28 image
output = model(input_data)
print("Model output shape:", output.shape)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")
```

---

# PyTorch Intermediate

## 2.1 Loss Functions

Loss functions measure how well the model performs on the training data.

```python
import torch.nn as nn

# Mean Squared Error Loss (for regression)
mse_loss = nn.MSELoss()
predictions = torch.tensor([2.5, 3.5, 4.5])
targets = torch.tensor([3.0, 3.5, 5.0])
loss = mse_loss(predictions, targets)
print("MSE Loss:", loss.item())

# Cross Entropy Loss (for classification)
ce_loss = nn.CrossEntropyLoss()
# Predictions: logits for 3 samples, 5 classes
logits = torch.randn(3, 5)
# Targets: class indices
targets = torch.tensor([1, 0, 4])
loss = ce_loss(logits, targets)
print("Cross Entropy Loss:", loss.item())

# Binary Cross Entropy Loss
bce_loss = nn.BCEWithLogitsLoss()
predictions = torch.randn(10, 1)
targets = torch.randint(0, 2, (10, 1)).float()
loss = bce_loss(predictions, targets)
print("BCE Loss:", loss.item())
```

## 2.2 Optimizers

Optimizers update model parameters based on gradients.

```python
import torch.optim as optim

# Create a simple model
model = nn.Linear(10, 1)

# Different optimizers
sgd = optim.SGD(model.parameters(), lr=0.01)
adam = optim.Adam(model.parameters(), lr=0.001)
rmsprop = optim.RMSprop(model.parameters(), lr=0.01)
adamw = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

# Training step example with SGD
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
criterion = nn.MSELoss()

for epoch in range(5):
    # Forward pass
    inputs = torch.randn(32, 10)
    targets = torch.randn(32, 1)
    outputs = model(inputs)
    
    # Compute loss
    loss = criterion(outputs, targets)
    
    # Backward pass
    optimizer.zero_grad()  # Clear previous gradients
    loss.backward()        # Compute gradients
    optimizer.step()       # Update parameters
    
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

## 2.3 Training Loop

A complete training loop for a neural network.

```python
def train_model(model, train_loader, criterion, optimizer, num_epochs, device):
    """
    Complete training loop for a PyTorch model.
    """
    model.to(device)
    model.train()
    
    for epoch in range(num_epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # Move data to device
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Zero the gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch+1}, Batch: {batch_idx}, Loss: {loss.item():.4f}')
        
        epoch_loss = running_loss / len(train_loader)
        accuracy = 100. * correct / total
        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {accuracy:.2f}%')

# Example usage
# model = SimpleNet()
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# train_model(model, train_loader, criterion, optimizer, num_epochs=10, device='cuda')
```

## 2.4 Validation and Testing

```python
def validate_model(model, val_loader, criterion, device):
    """
    Validation loop for a PyTorch model.
    """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():  # Disable gradient computation
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avg_loss = val_loss / len(val_loader)
    accuracy = 100. * correct / total
    print(f'Validation Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
    
    return avg_loss, accuracy
```

## 2.5 Saving and Loading Models

```python
# Save entire model
torch.save(model, 'model_complete.pth')

# Save only state dict (recommended)
torch.save(model.state_dict(), 'model_weights.pth')

# Save checkpoint with optimizer state
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}
torch.save(checkpoint, 'checkpoint.pth')

# Load model
model = torch.load('model_complete.pth')

# Load state dict
model = SimpleNet()
model.load_state_dict(torch.load('model_weights.pth'))

# Load checkpoint
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
epoch = checkpoint['epoch']
loss = checkpoint['loss']
```

---

# PyTorch Advanced

## 3.1 Custom Datasets and DataLoaders

```python
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

class CustomImageDataset(Dataset):
    """Custom dataset for loading images."""
    
    def __init__(self, img_dir, annotations_file, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        # Load annotations (image_name, label)
        self.annotations = self._load_annotations(annotations_file)
    
    def _load_annotations(self, annotations_file):
        # Implement annotation loading logic
        annotations = []
        # Example: read from CSV or JSON
        return annotations
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        img_path, label = self.annotations[idx]
        image = Image.open(os.path.join(self.img_dir, img_path)).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Define transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])

# Create dataset and dataloader
# dataset = CustomImageDataset('data/images', 'data/annotations.csv', transform=transform)
# dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
```

## 3.2 Custom Layers and Modules

```python
class CustomConvBlock(nn.Module):
    """Custom convolutional block with Conv2d, BatchNorm, and ReLU."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(CustomConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class ResidualBlock(nn.Module):
    """Residual block with skip connection."""
    
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual  # Skip connection
        out = self.relu(out)
        return out
```

## 3.3 Learning Rate Scheduling

```python
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, CosineAnnealingLR

# Step LR: reduce LR every step_size epochs
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

# Reduce on Plateau: reduce when metric stops improving
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)

# Cosine Annealing
scheduler = CosineAnnealingLR(optimizer, T_max=100)

# Usage in training loop
for epoch in range(num_epochs):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
    val_loss = validate(model, val_loader, criterion)
    
    # Step the scheduler
    scheduler.step()  # For StepLR and CosineAnnealing
    # scheduler.step(val_loss)  # For ReduceLROnPlateau
    
    print(f"Current LR: {optimizer.param_groups[0]['lr']}")
```

## 3.4 Data Augmentation

```python
from torchvision import transforms

# Comprehensive augmentation pipeline
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3))
])

# Validation transform (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

## 3.5 Transfer Learning

```python
from torchvision import models

# Load pretrained ResNet50
resnet = models.resnet50(pretrained=True)

# Freeze all layers
for param in resnet.parameters():
    param.requires_grad = False

# Replace final layer for custom number of classes
num_classes = 10
resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)

# Only final layer parameters will be trained
optimizer = optim.Adam(resnet.fc.parameters(), lr=0.001)

# Fine-tuning: unfreeze some layers
def unfreeze_layers(model, num_layers=2):
    # Unfreeze last n layers
    layers = list(model.children())
    for layer in layers[-num_layers:]:
        for param in layer.parameters():
            param.requires_grad = True

unfreeze_layers(resnet, num_layers=3)
```

## 3.6 Mixed Precision Training

```python
from torch.cuda.amp import autocast, GradScaler

# Initialize gradient scaler
scaler = GradScaler()

model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(num_epochs):
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with autocast
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```

---

# YOLO Evolution

## Overview of YOLO (You Only Look Once)

YOLO is a revolutionary object detection algorithm that treats object detection as a regression problem. Unlike traditional methods that use region proposals, YOLO processes the entire image in a single forward pass, making it extremely fast.

### Key Innovations Across Versions:

1. **YOLO v1 (2016)**: First real-time object detector, divided image into grid
2. **YOLO v2/v9000 (2016)**: Better, Faster, Stronger - improved accuracy and speed
3. **YOLO v3 (2018)**: Multi-scale predictions, better small object detection
4. **YOLO v4 (2020)**: CSPDarknet53, numerous tricks for performance
5. **YOLO v5 (2020)**: PyTorch implementation, user-friendly, production-ready
6. **YOLO v6 (2022)**: Industrial applications, hardware-aware design
7. **YOLO v7 (2022)**: Trainable bag-of-freebies, state-of-the-art speed/accuracy
8. **YOLO v8 (2023)**: Ultralytics version, anchor-free, improved architecture
9. **YOLO v9 (2024)**: Programmable Gradient Information (PGI)
10. **YOLO v10 (2024)**: NMS-free training, efficiency improvements
11. **YOLO v11 (2024)**: Latest version with enhanced architecture

---

# YOLO Implementations

## YOLO v1 Implementation

YOLO v1 divides the input image into an S×S grid and predicts B bounding boxes per grid cell.

```python
import torch
import torch.nn as nn

class YOLOv1(nn.Module):
    """
    YOLO v1 Implementation
    
    Architecture:
    - 24 Convolutional layers
    - 2 Fully connected layers
    - Grid: 7x7
    - Bounding boxes per cell: 2
    - Classes: num_classes
    """
    
    def __init__(self, num_classes=20):
        super(YOLOv1, self).__init__()
        self.num_classes = num_classes
        self.S = 7  # Grid size
        self.B = 2  # Bounding boxes per cell
        self.C = num_classes
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # Conv Layer 1
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Layer 2
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Layers 3-5
            nn.Conv2d(192, 128, kernel_size=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(256, 256, kernel_size=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Layers 6-13
            self._make_conv_layers([512, 256, 512, 256, 512, 256, 512, 256, 512]),
            nn.Conv2d(512, 512, kernel_size=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(512, 1024, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Layers 14-20
            self._make_conv_layers([1024, 512, 1024, 512, 1024]),
            nn.Conv2d(1024, 1024, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(1024, 1024, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            
            # Conv Layers 21-24
            nn.Conv2d(1024, 1024, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(1024, 1024, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * 1024, 4096),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(4096, self.S * self.S * (self.B * 5 + self.C))
        )
    
    def _make_conv_layers(self, channels):
        layers = []
        for i in range(0, len(channels) - 1, 2):
            layers.extend([
                nn.Conv2d(channels[i], channels[i+1], kernel_size=1),
                nn.LeakyReLU(0.1),
                nn.Conv2d(channels[i+1], channels[i], kernel_size=3, padding=1) if i+2 < len(channels) else nn.Identity(),
                nn.LeakyReLU(0.1) if i+2 < len(channels) else nn.Identity(),
            ])
        return nn.Sequential(*[l for l in layers if not isinstance(l, nn.Identity)])
    
    def forward(self, x):
        x = self.features(x)
        x = self.fc(x)
        # Reshape to (batch, S, S, B*5 + C)
        x = x.view(-1, self.S, self.S, self.B * 5 + self.C)
        return x

# YOLO v1 Loss Function
class YOLOv1Loss(nn.Module):
    """
    YOLO v1 Loss Function
    Combines:
    - Localization loss (bounding box coordinates)
    - Confidence loss (objectness)
    - Classification loss (class probabilities)
    """
    
    def __init__(self, S=7, B=2, C=20, lambda_coord=5, lambda_noobj=0.5):
        super(YOLOv1Loss, self).__init__()
        self.S = S
        self.B = B
        self.C = C
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
    
    def forward(self, predictions, targets):
        """
        predictions: (batch_size, S, S, B*5 + C)
        targets: (batch_size, S, S, B*5 + C)
        """
        # Split predictions
        batch_size = predictions.size(0)
        
        # Coordinate predictions
        coord_pred = predictions[..., :self.B*4].contiguous().view(batch_size, self.S, self.S, self.B, 4)
        # Confidence predictions
        conf_pred = predictions[..., self.B*4:self.B*5].contiguous().view(batch_size, self.S, self.S, self.B)
        # Class predictions
        class_pred = predictions[..., self.B*5:]
        
        # Targets
        coord_target = targets[..., :self.B*4].contiguous().view(batch_size, self.S, self.S, self.B, 4)
        conf_target = targets[..., self.B*4:self.B*5].contiguous().view(batch_size, self.S, self.S, self.B)
        class_target = targets[..., self.B*5:]
        
        # Object mask
        obj_mask = conf_target > 0
        noobj_mask = conf_target == 0
        
        # Localization loss (only for cells with objects)
        coord_loss = self.lambda_coord * torch.sum(obj_mask.unsqueeze(-1) * (coord_pred - coord_target) ** 2)
        
        # Confidence loss
        conf_loss_obj = torch.sum(obj_mask * (conf_pred - conf_target) ** 2)
        conf_loss_noobj = self.lambda_noobj * torch.sum(noobj_mask * (conf_pred - conf_target) ** 2)
        
        # Classification loss
        class_loss = torch.sum(obj_mask[..., 0].unsqueeze(-1) * (class_pred - class_target) ** 2)
        
        total_loss = coord_loss + conf_loss_obj + conf_loss_noobj + class_loss
        return total_loss / batch_size

# Example usage
model = YOLOv1(num_classes=20)
criterion = YOLOv1Loss(S=7, B=2, C=20)

# Dummy input
x = torch.randn(4, 3, 448, 448)
output = model(x)
print(f"YOLO v1 Output Shape: {output.shape}")  # (4, 7, 7, 30)
```

## YOLO v2/v9000 Implementation

YOLO v2 introduces batch normalization, anchor boxes, and multi-scale training.

```python
class DarkNet19(nn.Module):
    """DarkNet-19 backbone for YOLO v2"""
    
    def __init__(self):
        super(DarkNet19, self).__init__()
        
        self.features = nn.Sequential(
            # Layer 1-5
            self._conv_bn_leaky(3, 32, 3),
            nn.MaxPool2d(2, 2),
            self._conv_bn_leaky(32, 64, 3),
            nn.MaxPool2d(2, 2),
            
            # Layer 6-8
            self._conv_bn_leaky(64, 128, 3),
            self._conv_bn_leaky(128, 64, 1),
            self._conv_bn_leaky(64, 128, 3),
            nn.MaxPool2d(2, 2),
            
            # Layer 9-13
            self._conv_bn_leaky(128, 256, 3),
            self._conv_bn_leaky(256, 128, 1),
            self._conv_bn_leaky(128, 256, 3),
            self._conv_bn_leaky(256, 128, 1),
            self._conv_bn_leaky(128, 256, 3),
            nn.MaxPool2d(2, 2),
            
            # Layer 14-18
            self._conv_bn_leaky(256, 512, 3),
            self._conv_bn_leaky(512, 256, 1),
            self._conv_bn_leaky(256, 512, 3),
            self._conv_bn_leaky(512, 256, 1),
            self._conv_bn_leaky(256, 512, 3),
            nn.MaxPool2d(2, 2),
            
            # Layer 19-23
            self._conv_bn_leaky(512, 1024, 3),
            self._conv_bn_leaky(1024, 512, 1),
            self._conv_bn_leaky(512, 1024, 3),
            self._conv_bn_leaky(1024, 512, 1),
            self._conv_bn_leaky(512, 1024, 3),
        )
    
    def _conv_bn_leaky(self, in_channels, out_channels, kernel_size, stride=1):
        padding = (kernel_size - 1) // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True)
        )
    
    def forward(self, x):
        return self.features(x)

class YOLOv2(nn.Module):
    """
    YOLO v2 Implementation
    
    Improvements over v1:
    - Batch Normalization
    - Anchor boxes
    - Dimension clusters
    - Direct location prediction
    - Fine-grained features (passthrough layer)
    - Multi-scale training
    """
    
    def __init__(self, num_classes=20, num_anchors=5):
        super(YOLOv2, self).__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # Backbone
        self.darknet = DarkNet19()
        
        # Detection layers
        self.detection = nn.Sequential(
            self._conv_bn_leaky(1024, 1024, 3),
            self._conv_bn_leaky(1024, 1024, 3),
        )
        
        # Output layer
        # Each anchor predicts: 4 coords + 1 confidence + num_classes
        self.conv_out = nn.Conv2d(1024, num_anchors * (5 + num_classes), 1)
    
    def _conv_bn_leaky(self, in_channels, out_channels, kernel_size, stride=1):
        padding = (kernel_size - 1) // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True)
        )
    
    def forward(self, x):
        x = self.darknet(x)
        x = self.detection(x)
        x = self.conv_out(x)
        return x

# Example usage
model_v2 = YOLOv2(num_classes=20, num_anchors=5)
x = torch.randn(4, 3, 416, 416)
output = model_v2(x)
print(f"YOLO v2 Output Shape: {output.shape}")
```

## YOLO v3 Implementation

YOLO v3 uses multi-scale predictions with three different scales.

```python
class ResidualBlock(nn.Module):
    """Residual block for Darknet-53"""
    
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels // 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels // 2)
        self.conv2 = nn.Conv2d(channels // 2, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.leaky = nn.LeakyReLU(0.1)
    
    def forward(self, x):
        residual = x
        out = self.leaky(self.bn1(self.conv1(x)))
        out = self.leaky(self.bn2(self.conv2(out)))
        out += residual
        return out

class DarkNet53(nn.Module):
    """DarkNet-53 backbone for YOLO v3"""
    
    def __init__(self):
        super(DarkNet53, self).__init__()
        
        self.conv1 = self._conv_bn_leaky(3, 32, 3)
        
        self.conv2 = self._conv_bn_leaky(32, 64, 3, stride=2)
        self.res_block1 = self._make_layer(64, num_blocks=1)
        
        self.conv3 = self._conv_bn_leaky(64, 128, 3, stride=2)
        self.res_block2 = self._make_layer(128, num_blocks=2)
        
        self.conv4 = self._conv_bn_leaky(128, 256, 3, stride=2)
        self.res_block3 = self._make_layer(256, num_blocks=8)
        
        self.conv5 = self._conv_bn_leaky(256, 512, 3, stride=2)
        self.res_block4 = self._make_layer(512, num_blocks=8)
        
        self.conv6 = self._conv_bn_leaky(512, 1024, 3, stride=2)
        self.res_block5 = self._make_layer(1024, num_blocks=4)
    
    def _conv_bn_leaky(self, in_channels, out_channels, kernel_size, stride=1):
        padding = (kernel_size - 1) // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1)
        )
    
    def _make_layer(self, channels, num_blocks):
        layers = []
        for _ in range(num_blocks):
            layers.append(ResidualBlock(channels))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.res_block1(x)
        x = self.conv3(x)
        x = self.res_block2(x)
        x = self.conv4(x)
        route1 = self.res_block3(x)  # 52x52
        x = self.conv5(route1)
        route2 = self.res_block4(x)  # 26x26
        x = self.conv6(route2)
        route3 = self.res_block5(x)  # 13x13
        return route1, route2, route3

class YOLOv3(nn.Module):
    """
    YOLO v3 Implementation
    
    Features:
    - Multi-scale predictions (3 scales)
    - Feature Pyramid Network (FPN)
    - Better small object detection
    - Logistic regression for objectness
    """
    
    def __init__(self, num_classes=80, num_anchors=3):
        super(YOLOv3, self).__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        self.backbone = DarkNet53()
        
        # Detection head for scale 1 (13x13)
        self.det1 = self._make_detection_layer(1024, 512)
        self.conv1 = nn.Conv2d(512, num_anchors * (5 + num_classes), 1)
        
        # Upsample and concat for scale 2 (26x26)
        self.up1 = nn.Sequential(
            self._conv_bn_leaky(512, 256, 1),
            nn.Upsample(scale_factor=2, mode='nearest')
        )
        self.det2 = self._make_detection_layer(768, 256)
        self.conv2 = nn.Conv2d(256, num_anchors * (5 + num_classes), 1)
        
        # Upsample and concat for scale 3 (52x52)
        self.up2 = nn.Sequential(
            self._conv_bn_leaky(256, 128, 1),
            nn.Upsample(scale_factor=2, mode='nearest')
        )
        self.det3 = self._make_detection_layer(384, 128)
        self.conv3 = nn.Conv2d(128, num_anchors * (5 + num_classes), 1)
    
    def _conv_bn_leaky(self, in_channels, out_channels, kernel_size, stride=1):
        padding = (kernel_size - 1) // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1)
        )
    
    def _make_detection_layer(self, in_channels, out_channels):
        return nn.Sequential(
            self._conv_bn_leaky(in_channels, out_channels, 1),
            self._conv_bn_leaky(out_channels, out_channels * 2, 3),
            self._conv_bn_leaky(out_channels * 2, out_channels, 1),
            self._conv_bn_leaky(out_channels, out_channels * 2, 3),
            self._conv_bn_leaky(out_channels * 2, out_channels, 1),
        )
    
    def forward(self, x):
        route1, route2, route3 = self.backbone(x)
        
        # Scale 1: 13x13
        x1 = self.det1(route3)
        out1 = self.conv1(x1)
        
        # Scale 2: 26x26
        x2 = self.up1(x1)
        x2 = torch.cat([x2, route2], dim=1)
        x2 = self.det2(x2)
        out2 = self.conv2(x2)
        
        # Scale 3: 52x52
        x3 = self.up2(x2)
        x3 = torch.cat([x3, route1], dim=1)
        x3 = self.det3(x3)
        out3 = self.conv3(x3)
        
        return out1, out2, out3

# Example usage
model_v3 = YOLOv3(num_classes=80, num_anchors=3)
x = torch.randn(2, 3, 416, 416)
out1, out2, out3 = model_v3(x)
print(f"YOLO v3 Output Shapes: {out1.shape}, {out2.shape}, {out3.shape}")
```


## YOLO v4 Implementation

YOLO v4 introduces CSPDarknet53 backbone and many training tricks.

```python
class CSPBlock(nn.Module):
    """Cross Stage Partial block for CSPDarknet"""
    
    def __init__(self, in_channels, out_channels, num_blocks):
        super(CSPBlock, self).__init__()
        mid_channels = out_channels // 2
        
        self.downsample = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.leaky = nn.LeakyReLU(0.1)
        
        # Split path
        self.split_conv1 = self._conv_bn_leaky(out_channels, mid_channels, 1)
        self.split_conv2 = self._conv_bn_leaky(out_channels, mid_channels, 1)
        
        # Residual blocks
        self.residuals = nn.Sequential(
            *[ResidualBlock(mid_channels) for _ in range(num_blocks)]
        )
        
        # Concat and transition
        self.transition = self._conv_bn_leaky(mid_channels * 2, out_channels, 1)
    
    def _conv_bn_leaky(self, in_c, out_c, k, s=1):
        p = (k - 1) // 2
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1)
        )
    
    def forward(self, x):
        x = self.leaky(self.bn(self.downsample(x)))
        x1 = self.split_conv1(x)
        x2 = self.split_conv2(x)
        x2 = self.residuals(x2)
        x = torch.cat([x1, x2], dim=1)
        x = self.transition(x)
        return x

class CSPDarknet53(nn.Module):
    """CSPDarknet53 backbone for YOLO v4"""
    
    def __init__(self):
        super(CSPDarknet53, self).__init__()
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1)
        )
        
        self.stage1 = CSPBlock(32, 64, num_blocks=1)
        self.stage2 = CSPBlock(64, 128, num_blocks=2)
        self.stage3 = CSPBlock(128, 256, num_blocks=8)
        self.stage4 = CSPBlock(256, 512, num_blocks=8)
        self.stage5 = CSPBlock(512, 1024, num_blocks=4)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        c3 = self.stage3(x)  # 52x52
        c4 = self.stage4(c3)  # 26x26
        c5 = self.stage5(c4)  # 13x13
        return c3, c4, c5

class SPP(nn.Module):
    """Spatial Pyramid Pooling"""
    
    def __init__(self, pool_sizes=[5, 9, 13]):
        super(SPP, self).__init__()
        self.maxpools = nn.ModuleList([
            nn.MaxPool2d(pool_size, 1, pool_size // 2) 
            for pool_size in pool_sizes
        ])
    
    def forward(self, x):
        features = [x] + [maxpool(x) for maxpool in self.maxpools]
        return torch.cat(features, dim=1)

class YOLOv4(nn.Module):
    """
    YOLO v4 Implementation
    
    Features:
    - CSPDarknet53 backbone
    - SPP (Spatial Pyramid Pooling)
    - PANet (Path Aggregation Network)
    - Mish activation
    - Mosaic data augmentation
    - Self-adversarial training
    """
    
    def __init__(self, num_classes=80, num_anchors=3):
        super(YOLOv4, self).__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # Backbone
        self.backbone = CSPDarknet53()
        
        # SPP
        self.spp = SPP(pool_sizes=[5, 9, 13])
        
        # Neck (PANet)
        self.neck1 = self._make_neck_layer(2048, 512)  # After SPP concat
        self.neck2 = self._make_neck_layer(512, 256)
        self.neck3 = self._make_neck_layer(256, 128)
        
        # Detection heads
        self.head1 = nn.Conv2d(512, num_anchors * (5 + num_classes), 1)
        self.head2 = nn.Conv2d(256, num_anchors * (5 + num_classes), 1)
        self.head3 = nn.Conv2d(128, num_anchors * (5 + num_classes), 1)
        
        # Upsample layers
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
    
    def _make_neck_layer(self, in_channels, out_channels):
        return nn.Sequential(
            self._conv_bn_leaky(in_channels, out_channels, 1),
            self._conv_bn_leaky(out_channels, out_channels * 2, 3),
            self._conv_bn_leaky(out_channels * 2, out_channels, 1),
        )
    
    def _conv_bn_leaky(self, in_c, out_c, k, s=1):
        p = (k - 1) // 2
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1)
        )
    
    def forward(self, x):
        # Backbone
        c3, c4, c5 = self.backbone(x)
        
        # SPP on c5
        p5 = self.spp(c5)
        
        # Top-down pathway
        p5 = self.neck1(p5)
        out1 = self.head1(p5)
        
        p4 = self.up1(p5)
        p4 = torch.cat([p4, c4], dim=1)
        p4 = self.neck2(p4)
        out2 = self.head2(p4)
        
        p3 = self.up2(p4)
        p3 = torch.cat([p3, c3], dim=1)
        p3 = self.neck3(p3)
        out3 = self.head3(p3)
        
        return out1, out2, out3

# Example
model_v4 = YOLOv4(num_classes=80)
x = torch.randn(2, 3, 512, 512)
# outputs = model_v4(x)
print("YOLO v4 model created successfully")
```

## YOLO v5 Implementation

YOLO v5 is the PyTorch implementation by Ultralytics, known for ease of use.

```python
import math

class Focus(nn.Module):
    """Focus layer to reduce spatial dimensions"""
    
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1):
        super(Focus, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 4, out_channels, kernel_size, stride, 
                     padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
    
    def forward(self, x):
        # Split and stack to increase channels and reduce spatial dims
        return self.conv(torch.cat([
            x[..., ::2, ::2],
            x[..., 1::2, ::2],
            x[..., ::2, 1::2],
            x[..., 1::2, 1::2]
        ], dim=1))

class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions"""
    
    def __init__(self, in_channels, out_channels, num_blocks=1, shortcut=True):
        super(C3, self).__init__()
        mid_channels = out_channels // 2
        
        self.cv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True)
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True)
        )
        self.cv3 = nn.Sequential(
            nn.Conv2d(mid_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        
        self.bottlenecks = nn.Sequential(*[
            Bottleneck(mid_channels, mid_channels, shortcut) 
            for _ in range(num_blocks)
        ])
    
    def forward(self, x):
        return self.cv3(torch.cat([
            self.bottlenecks(self.cv1(x)),
            self.cv2(x)
        ], dim=1))

class Bottleneck(nn.Module):
    """Standard bottleneck"""
    
    def __init__(self, in_channels, out_channels, shortcut=True):
        super(Bottleneck, self).__init__()
        self.cv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        self.add = shortcut and in_channels == out_channels
    
    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class YOLOv5(nn.Module):
    """
    YOLO v5 Implementation
    
    Features:
    - Focus layer for downsampling
    - CSP (Cross Stage Partial) connections
    - SiLU/Swish activation
    - Auto-anchor optimization
    - Adaptive image scaling
    """
    
    def __init__(self, num_classes=80, depth_multiple=1.0, width_multiple=1.0):
        super(YOLOv5, self).__init__()
        
        # Adjust channels based on width_multiple
        def make_divisible(x, divisor=8):
            return int(math.ceil(x / divisor) * divisor)
        
        base_channels = [64, 128, 256, 512, 1024]
        channels = [make_divisible(c * width_multiple) for c in base_channels]
        
        # Backbone
        self.backbone = nn.ModuleList([
            Focus(3, channels[0], 3),
            nn.Sequential(
                nn.Conv2d(channels[0], channels[1], 3, 2, 1, bias=False),
                nn.BatchNorm2d(channels[1]),
                nn.SiLU(inplace=True)
            ),
            C3(channels[1], channels[1], num_blocks=int(3 * depth_multiple)),
            nn.Sequential(
                nn.Conv2d(channels[1], channels[2], 3, 2, 1, bias=False),
                nn.BatchNorm2d(channels[2]),
                nn.SiLU(inplace=True)
            ),
            C3(channels[2], channels[2], num_blocks=int(9 * depth_multiple)),
            nn.Sequential(
                nn.Conv2d(channels[2], channels[3], 3, 2, 1, bias=False),
                nn.BatchNorm2d(channels[3]),
                nn.SiLU(inplace=True)
            ),
            C3(channels[3], channels[3], num_blocks=int(9 * depth_multiple)),
            nn.Sequential(
                nn.Conv2d(channels[3], channels[4], 3, 2, 1, bias=False),
                nn.BatchNorm2d(channels[4]),
                nn.SiLU(inplace=True)
            ),
            C3(channels[4], channels[4], num_blocks=int(3 * depth_multiple)),
            SPP(pool_sizes=[5, 9, 13]),
        ])
    
    def forward(self, x):
        features = []
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in [4, 6, 9]:  # Save feature maps
                features.append(x)
        return features

# Example - different sizes
model_v5s = YOLOv5(num_classes=80, depth_multiple=0.33, width_multiple=0.50)  # YOLOv5s
model_v5m = YOLOv5(num_classes=80, depth_multiple=0.67, width_multiple=0.75)  # YOLOv5m
model_v5l = YOLOv5(num_classes=80, depth_multiple=1.0, width_multiple=1.0)   # YOLOv5l
print("YOLO v5 models created successfully")
```

## YOLO v6-v11 Modern Implementations

For YOLO v6-v11, we'll use the Ultralytics framework which provides state-of-the-art implementations.

```python
"""
YOLO v6-v11 are best used through their official implementations.
Below is example code for using them with the Ultralytics library.
"""

# YOLO v6 - Industrial applications
"""
from yolov6.core.inferer import Inferer

model = Inferer(source='image.jpg', weights='yolov6s.pt', device='cuda')
model.infer()
"""

# YOLO v7 - Trainable bag-of-freebies
"""
Key features:
- E-ELAN (Extended Efficient Layer Aggregation Network)
- Model scaling for concatenation-based models
- Planned re-parameterization
"""

# YOLO v8 - Ultralytics (Recommended for production)
class YOLOv8Example:
    """
    YOLO v8 by Ultralytics
    
    Features:
    - Anchor-free detection
    - New backbone and head architectures
    - Improved loss functions
    - Support for multiple tasks (detection, segmentation, classification)
    """
    
    @staticmethod
    def detection_example():
        """Object detection with YOLOv8"""
        from ultralytics import YOLO
        
        # Load model
        model = YOLO('yolov8n.pt')  # n, s, m, l, x variants
        
        # Train
        results = model.train(
            data='data.yaml',
            epochs=100,
            imgsz=640,
            batch=16,
            device='cuda'
        )
        
        # Predict
        results = model('image.jpg')
        
        # Export
        model.export(format='onnx')
    
    @staticmethod
    def segmentation_example():
        """Instance segmentation with YOLOv8"""
        from ultralytics import YOLO
        
        model = YOLO('yolov8n-seg.pt')
        results = model.train(
            data='data.yaml',
            epochs=100,
            imgsz=640,
            task='segment'
        )

# YOLO v9 - Programmable Gradient Information
"""
Key innovations:
- Programmable Gradient Information (PGI)
- Generalized Efficient Layer Aggregation Network (GELAN)
- Addresses information bottleneck problem
"""

class YOLOv9Concepts:
    """
    YOLO v9 introduces PGI to maintain complete information flow
    """
    
    @staticmethod
    def pgi_explanation():
        """
        PGI generates reliable gradients for deep networks by:
        1. Main branch for inference
        2. Auxiliary branch for gradient generation
        3. Multi-level auxiliary information
        """
        pass

# YOLO v10 - NMS-free training
"""
Key features:
- Consistent dual assignments for NMS-free training
- Efficiency-accuracy driven model design
- Reduced parameters and computation
"""

# YOLO v11 - Latest version (2024)
class YOLOv11Example:
    """
    YOLO v11 - Most recent version
    
    Improvements:
    - Enhanced architecture
    - Better feature extraction
    - Improved training strategies
    - State-of-the-art performance
    """
    
    @staticmethod
    def usage_example():
        """Using YOLO v11 with Ultralytics"""
        from ultralytics import YOLO
        
        # Load YOLOv11
        model = YOLO('yolo11n.pt')  # or yolo11s, yolo11m, yolo11l, yolo11x
        
        # Training
        results = model.train(
            data='tongue_dataset.yaml',
            epochs=100,
            imgsz=640,
            batch=16,
            device='cuda',
            workers=8,
            optimizer='AdamW',
            lr0=0.01,
            patience=50
        )
        
        # Validation
        metrics = model.val()
        
        # Prediction
        results = model.predict(
            source='test_images/',
            conf=0.25,
            iou=0.45,
            save=True
        )
        
        return results

print("Modern YOLO implementations overview complete")
```

---

# Tongue Detection with YOLO

Now let's implement a complete tongue detection system using the tongue images dataset.

## Dataset Preparation

```python
import kagglehub
import os
import shutil
from pathlib import Path
import yaml

class TongueDatasetPreparation:
    """Prepare tongue images dataset for YOLO training"""
    
    def __init__(self, output_dir='tongue_yolo_dataset'):
        self.output_dir = Path(output_dir)
        self.dataset_path = None
    
    def download_dataset(self):
        """Download tongue images dataset from Kaggle"""
        print("Downloading tongue images dataset...")
        self.dataset_path = kagglehub.dataset_download("muhammad151/tongue-images")
        print(f"Dataset downloaded to: {self.dataset_path}")
        return self.dataset_path
    
    def organize_for_yolo(self, train_ratio=0.8):
        """Organize dataset in YOLO format"""
        # Create directory structure
        dirs = {
            'train': self.output_dir / 'images' / 'train',
            'val': self.output_dir / 'images' / 'val',
            'train_labels': self.output_dir / 'labels' / 'train',
            'val_labels': self.output_dir / 'labels' / 'val'
        }
        
        for dir_path in dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print("Dataset organized for YOLO training")
        return dirs
    
    def create_yaml_config(self, num_classes, class_names):
        """Create YAML configuration file for YOLO"""
        config = {
            'path': str(self.output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'nc': num_classes,
            'names': class_names
        }
        
        yaml_path = self.output_dir / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"YAML config created at: {yaml_path}")
        return yaml_path

# Usage example
def prepare_tongue_dataset():
    """Complete dataset preparation pipeline"""
    prep = TongueDatasetPreparation()
    
    # Download dataset
    dataset_path = prep.download_dataset()
    
    # Organize for YOLO
    dirs = prep.organize_for_yolo(train_ratio=0.8)
    
    # Create config (customize based on actual dataset)
    yaml_path = prep.create_yaml_config(
        num_classes=1,  # Assuming binary: tongue/no-tongue
        class_names=['tongue']
    )
    
    return yaml_path
```

## Training YOLO on Tongue Images

```python
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path

class TongueDetectionTrainer:
    """Train YOLO models for tongue detection"""
    
    def __init__(self, model_version='yolo11n.pt', data_yaml='tongue_yolo_dataset/data.yaml'):
        self.model_version = model_version
        self.data_yaml = data_yaml
        self.model = None
        self.results = None
    
    def initialize_model(self):
        """Initialize YOLO model"""
        print(f"Initializing {self.model_version}...")
        self.model = YOLO(self.model_version)
        return self.model
    
    def train(self, epochs=100, imgsz=640, batch=16, **kwargs):
        """Train the model"""
        if self.model is None:
            self.initialize_model()
        
        print("Starting training...")
        self.results = self.model.train(
            data=self.data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            workers=8,
            patience=50,
            save=True,
            plots=True,
            **kwargs
        )
        
        print("Training completed!")
        return self.results
    
    def validate(self):
        """Validate the trained model"""
        if self.model is None:
            raise ValueError("Model not initialized or trained")
        
        metrics = self.model.val()
        return metrics
    
    def predict(self, source, conf=0.25, save=True):
        """Make predictions on new images"""
        if self.model is None:
            raise ValueError("Model not initialized or trained")
        
        results = self.model.predict(
            source=source,
            conf=conf,
            save=save,
            save_txt=True,
            save_conf=True
        )
        
        return results
    
    def export_model(self, format='onnx'):
        """Export model to different formats"""
        if self.model is None:
            raise ValueError("Model not initialized or trained")
        
        self.model.export(format=format)
        print(f"Model exported to {format} format")

# Complete training pipeline for all YOLO versions
def train_all_yolo_versions_on_tongue():
    """Train multiple YOLO versions on tongue dataset"""
    
    # Prepare dataset
    yaml_path = prepare_tongue_dataset()
    
    # YOLO versions to train
    versions = [
        'yolov8n.pt',   # YOLO v8 nano
        'yolov8s.pt',   # YOLO v8 small
        'yolo11n.pt',   # YOLO v11 nano
        'yolo11s.pt',   # YOLO v11 small
    ]
    
    results_summary = {}
    
    for version in versions:
        print(f"\n{'='*50}")
        print(f"Training {version}")
        print(f"{'='*50}\n")
        
        trainer = TongueDetectionTrainer(
            model_version=version,
            data_yaml=yaml_path
        )
        
        # Train
        results = trainer.train(
            epochs=100,
            imgsz=640,
            batch=16,
            optimizer='AdamW',
            lr0=0.01,
            cos_lr=True,
            augment=True
        )
        
        # Validate
        metrics = trainer.validate()
        results_summary[version] = metrics
        
        # Export
        trainer.export_model(format='onnx')
    
    return results_summary

# Example usage
if __name__ == '__main__':
    # Train a single model
    trainer = TongueDetectionTrainer(
        model_version='yolo11n.pt',
        data_yaml='tongue_yolo_dataset/data.yaml'
    )
    
    trainer.train(epochs=100, imgsz=640, batch=16)
    metrics = trainer.validate()
    
    print(f"Validation metrics: {metrics}")
```

## Custom YOLO Training from Scratch

For educational purposes, here's how to train YOLO from scratch:

```python
class CustomYOLOTraining:
    """Custom YOLO training implementation for learning purposes"""
    
    def __init__(self, model, train_loader, val_loader, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
    
    def compute_loss(self, predictions, targets):
        """
        Compute YOLO loss (simplified version)
        """
        # Separate predictions
        pred_boxes = predictions[..., :4]
        pred_conf = predictions[..., 4:5]
        pred_class = predictions[..., 5:]
        
        # Separate targets
        target_boxes = targets[..., :4]
        target_conf = targets[..., 4:5]
        target_class = targets[..., 5:]
        
        # Box loss (MSE for coordinates)
        box_loss = F.mse_loss(pred_boxes, target_boxes, reduction='sum')
        
        # Confidence loss (BCE)
        conf_loss = F.binary_cross_entropy_with_logits(
            pred_conf, target_conf, reduction='sum'
        )
        
        # Classification loss (BCE for multi-label)
        class_loss = F.binary_cross_entropy_with_logits(
            pred_class, target_class, reduction='sum'
        )
        
        total_loss = box_loss + conf_loss + class_loss
        return total_loss, box_loss, conf_loss, class_loss
    
    def train_epoch(self, optimizer):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_idx, (images, targets) in enumerate(self.train_loader):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            predictions = self.model(images)
            
            # Compute loss
            loss, box_loss, conf_loss, class_loss = self.compute_loss(
                predictions, targets
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}/{len(self.train_loader)}, '
                      f'Loss: {loss.item():.4f}, '
                      f'Box: {box_loss.item():.4f}, '
                      f'Conf: {conf_loss.item():.4f}, '
                      f'Class: {class_loss.item():.4f}')
        
        return total_loss / len(self.train_loader)
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for images, targets in self.val_loader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                predictions = self.model(images)
                loss, _, _, _ = self.compute_loss(predictions, targets)
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self, num_epochs, lr=0.001):
        """Full training loop"""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs
        )
        
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss = self.train_epoch(optimizer)
            
            # Validate
            val_loss = self.validate()
            
            # Step scheduler
            scheduler.step()
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'best_tongue_detector.pth')
                print("Saved best model!")

# Example usage with YOLOv3
def train_yolov3_on_tongue():
    """Example of training YOLOv3 from scratch on tongue dataset"""
    
    # Initialize model
    model = YOLOv3(num_classes=1, num_anchors=3)
    
    # Create data loaders (pseudo-code, adjust based on actual dataset)
    # train_loader = create_tongue_dataloader(split='train')
    # val_loader = create_tongue_dataloader(split='val')
    
    # Initialize trainer
    # trainer = CustomYOLOTraining(model, train_loader, val_loader)
    
    # Train
    # trainer.train(num_epochs=100, lr=0.001)
    
    print("Training pipeline ready")

train_yolov3_on_tongue()
```

## Inference and Visualization

```python
import cv2
import numpy as np
from PIL import Image

class TongueDetectionInference:
    """Inference and visualization for tongue detection"""
    
    def __init__(self, model_path, conf_threshold=0.25, iou_threshold=0.45):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
    
    def detect_tongue(self, image_path):
        """Detect tongue in a single image"""
        results = self.model.predict(
            source=image_path,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        return results[0]
    
    def visualize_detection(self, image_path, save_path=None):
        """Visualize detection results"""
        result = self.detect_tongue(image_path)
        
        # Get annotated image
        annotated_img = result.plot()
        
        if save_path:
            cv2.imwrite(save_path, annotated_img)
        
        return annotated_img
    
    def batch_inference(self, image_folder, output_folder):
        """Run inference on multiple images"""
        results = self.model.predict(
            source=image_folder,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            save=True,
            project=output_folder
        )
        return results
    
    def extract_tongue_features(self, image_path):
        """Extract bounding box and confidence for detected tongues"""
        result = self.detect_tongue(image_path)
        
        detections = []
        for box in result.boxes:
            detection = {
                'bbox': box.xyxy[0].cpu().numpy().tolist(),
                'confidence': float(box.conf[0]),
                'class': int(box.cls[0])
            }
            detections.append(detection)
        
        return detections

# Real-time tongue detection
class RealtimeTongueDetection:
    """Real-time tongue detection from webcam"""
    
    def __init__(self, model_path, conf_threshold=0.25):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
    
    def run_webcam_detection(self, camera_id=0):
        """Run real-time detection on webcam feed"""
        cap = cv2.VideoCapture(camera_id)
        
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run detection
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                verbose=False
            )
            
            # Annotate frame
            annotated_frame = results[0].plot()
            
            # Display
            cv2.imshow('Tongue Detection', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

# Usage examples
def inference_examples():
    """Demonstrate various inference scenarios"""
    
    # Single image inference
    detector = TongueDetectionInference('best_tongue_detector.pt')
    
    # Detect tongue
    result = detector.detect_tongue('sample_tongue.jpg')
    
    # Visualize
    annotated = detector.visualize_detection(
        'sample_tongue.jpg',
        save_path='detection_result.jpg'
    )
    
    # Batch inference
    results = detector.batch_inference(
        'test_images/',
        'output_detections/'
    )
    
    # Extract features
    features = detector.extract_tongue_features('sample_tongue.jpg')
    print(f"Detected features: {features}")
    
    # Real-time detection (uncomment to use)
    # realtime = RealtimeTongueDetection('best_tongue_detector.pt')
    # realtime.run_webcam_detection()

print("Inference module ready")
```

## Performance Evaluation

```python
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

class YOLOEvaluator:
    """Evaluate YOLO model performance"""
    
    def __init__(self, model_path, val_data_yaml):
        self.model = YOLO(model_path)
        self.val_data_yaml = val_data_yaml
    
    def calculate_map(self):
        """Calculate mAP (mean Average Precision)"""
        metrics = self.model.val(data=self.val_data_yaml)
        
        results = {
            'mAP50': metrics.box.map50,
            'mAP50-95': metrics.box.map,
            'precision': metrics.box.mp,
            'recall': metrics.box.mr,
        }
        
        return results
    
    def plot_confusion_matrix(self):
        """Plot confusion matrix"""
        # Ultralytics YOLO automatically generates confusion matrix during val()
        metrics = self.model.val(data=self.val_data_yaml, plots=True)
        print("Confusion matrix saved in runs/detect/val/")
        return metrics
    
    def plot_precision_recall_curve(self):
        """Plot precision-recall curve"""
        metrics = self.model.val(data=self.val_data_yaml, plots=True)
        print("PR curve saved in runs/detect/val/")
        return metrics
    
    def speed_benchmark(self, image_size=640, batch_size=1):
        """Benchmark inference speed"""
        import time
        
        # Create dummy data
        dummy_img = torch.randn(batch_size, 3, image_size, image_size)
        
        # Warm up
        for _ in range(10):
            _ = self.model.predict(dummy_img, verbose=False)
        
        # Benchmark
        times = []
        for _ in range(100):
            start = time.time()
            _ = self.model.predict(dummy_img, verbose=False)
            times.append(time.time() - start)
        
        avg_time = np.mean(times)
        fps = 1.0 / avg_time
        
        print(f"Average inference time: {avg_time*1000:.2f} ms")
        print(f"FPS: {fps:.2f}")
        
        return {'avg_time_ms': avg_time * 1000, 'fps': fps}

# Compare different YOLO versions
def compare_yolo_versions():
    """Compare performance of different YOLO versions"""
    
    versions = {
        'YOLOv8n': 'runs/detect/yolov8n/weights/best.pt',
        'YOLOv8s': 'runs/detect/yolov8s/weights/best.pt',
        'YOLOv11n': 'runs/detect/yolo11n/weights/best.pt',
        'YOLOv11s': 'runs/detect/yolo11s/weights/best.pt',
    }
    
    results = {}
    
    for name, model_path in versions.items():
        print(f"\nEvaluating {name}...")
        evaluator = YOLOEvaluator(model_path, 'tongue_yolo_dataset/data.yaml')
        
        # Calculate metrics
        metrics = evaluator.calculate_map()
        speed = evaluator.speed_benchmark()
        
        results[name] = {**metrics, **speed}
    
    # Create comparison table
    import pandas as pd
    df = pd.DataFrame(results).T
    print("\nComparison Results:")
    print(df)
    
    return df

print("Evaluation module ready")
```

## Conclusion

This comprehensive guide covered:

1. **PyTorch Basics**: Tensors, autograd, basic neural networks
2. **PyTorch Intermediate**: Loss functions, optimizers, training loops
3. **PyTorch Advanced**: Custom datasets, layers, transfer learning, mixed precision
4. **YOLO Evolution**: From v1 to v11, understanding the progression
5. **YOLO Implementations**: Detailed code for v1, v2, v3, v4, v5, and modern versions
6. **Tongue Detection**: Complete pipeline using the tongue images dataset

### Next Steps

1. Download the tongue images dataset using `kagglehub`
2. Prepare the dataset in YOLO format
3. Train multiple YOLO versions and compare results
4. Fine-tune the best model for your specific use case
5. Deploy the model for real-time tongue detection

### Additional Resources

- PyTorch Documentation: https://pytorch.org/docs/
- Ultralytics YOLO: https://docs.ultralytics.com/
- YOLO Papers: Original YOLO papers from v1 to v11
- Kaggle Tongue Dataset: muhammad151/tongue-images

