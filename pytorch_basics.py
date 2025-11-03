"""
PyTorch Basics - Comprehensive Examples
From the PyTorch and YOLO Guide
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def tensor_examples():
    """Examples of creating and manipulating tensors"""
    print("=" * 50)
    print("TENSOR EXAMPLES")
    print("=" * 50)
    
    # Create a tensor from a list
    tensor_1d = torch.tensor([1, 2, 3, 4, 5])
    print("1D Tensor:", tensor_1d)
    
    # Create a 2D tensor
    tensor_2d = torch.tensor([[1, 2, 3], [4, 5, 6]])
    print("\n2D Tensor:\n", tensor_2d)
    
    # Create tensors with specific values
    zeros = torch.zeros(3, 3)
    ones = torch.ones(2, 4)
    random_tensor = torch.randn(2, 3)
    
    print("\nZeros:\n", zeros)
    print("\nOnes:\n", ones)
    print("\nRandom:\n", random_tensor)
    
    # Create tensor with specific data type
    float_tensor = torch.tensor([1, 2, 3], dtype=torch.float32)
    int_tensor = torch.tensor([1.5, 2.5, 3.5], dtype=torch.int32)
    print("\nFloat tensor:", float_tensor)
    print("Int tensor:", int_tensor)


def tensor_operations():
    """Examples of tensor operations"""
    print("\n" + "=" * 50)
    print("TENSOR OPERATIONS")
    print("=" * 50)
    
    # Basic arithmetic operations
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([4, 5, 6])
    
    addition = a + b
    subtraction = a - b
    multiplication = a * b
    division = a / b
    
    print("Addition:", addition)
    print("Subtraction:", subtraction)
    print("Multiplication:", multiplication)
    print("Division:", division)
    
    # Matrix operations
    matrix_a = torch.randn(3, 4)
    matrix_b = torch.randn(4, 2)
    matrix_product = torch.mm(matrix_a, matrix_b)
    print("\nMatrix A shape:", matrix_a.shape)
    print("Matrix B shape:", matrix_b.shape)
    print("Matrix Product shape:", matrix_product.shape)
    
    # Reshaping tensors
    original = torch.randn(2, 3, 4)
    reshaped = original.view(6, 4)
    flattened = original.view(-1)
    print("\nOriginal shape:", original.shape)
    print("Reshaped:", reshaped.shape)
    print("Flattened:", flattened.shape)


def autograd_examples():
    """Examples of automatic differentiation"""
    print("\n" + "=" * 50)
    print("AUTOGRAD EXAMPLES")
    print("=" * 50)
    
    # Simple autograd example
    x = torch.tensor([2.0], requires_grad=True)
    y = x ** 2 + 3 * x + 1
    
    y.backward()
    print(f"dy/dx at x=2: {x.grad.item()}")  # Should be 2*x + 3 = 7
    
    # Multiple inputs
    x1 = torch.tensor([1.0], requires_grad=True)
    x2 = torch.tensor([2.0], requires_grad=True)
    z = x1 ** 2 + x2 ** 3
    
    z.backward()
    print(f"dz/dx1: {x1.grad.item()}")  # 2*x1 = 2
    print(f"dz/dx2: {x2.grad.item()}")  # 3*x2^2 = 12
    
    # Gradient accumulation example
    x = torch.tensor([1.0], requires_grad=True)
    for i in range(3):
        y = x ** 2
        y.backward()
        print(f"Iteration {i+1}, gradient: {x.grad.item()}")
        x.grad.zero_()  # Reset gradients


class SimpleNet(nn.Module):
    """Simple neural network example"""
    
    def __init__(self, input_size=784, hidden_size=128, num_classes=10):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 64)
        self.fc3 = nn.Linear(64, num_classes)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def neural_network_example():
    """Example of creating and using a simple neural network"""
    print("\n" + "=" * 50)
    print("NEURAL NETWORK EXAMPLE")
    print("=" * 50)
    
    # Create the network
    model = SimpleNet()
    
    # Create dummy input (batch of 32 samples, 784 features each)
    input_data = torch.randn(32, 784)
    
    # Forward pass
    output = model(input_data)
    print("Input shape:", input_data.shape)
    print("Output shape:", output.shape)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Display model architecture
    print("\nModel Architecture:")
    print(model)


def gpu_example():
    """Example of moving tensors to GPU"""
    print("\n" + "=" * 50)
    print("GPU EXAMPLE")
    print("=" * 50)
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("CUDA is available!")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("CUDA is not available, using CPU")
    
    # Create tensor and move to device
    tensor = torch.randn(3, 3)
    tensor_device = tensor.to(device)
    print(f"\nTensor device: {tensor_device.device}")
    
    # Perform operations on device
    a = torch.randn(1000, 1000).to(device)
    b = torch.randn(1000, 1000).to(device)
    c = torch.mm(a, b)
    print(f"Result device: {c.device}")


def main():
    """Run all examples"""
    print("\n" + "=" * 50)
    print("PyTorch Basics - Comprehensive Examples")
    print("=" * 50)
    
    tensor_examples()
    tensor_operations()
    autograd_examples()
    neural_network_example()
    gpu_example()
    
    print("\n" + "=" * 50)
    print("All examples completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()
