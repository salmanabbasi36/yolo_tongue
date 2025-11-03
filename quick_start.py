"""
Quick Start Examples for PyTorch and YOLO Guide
This script provides simple examples to get started quickly
"""

import torch
import torch.nn as nn


def example_1_tensors():
    """Example 1: Working with PyTorch Tensors"""
    print("\n" + "="*60)
    print("EXAMPLE 1: PyTorch Tensors")
    print("="*60)
    
    # Create tensors
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    y = torch.ones(2, 2)
    
    print("Tensor x:")
    print(x)
    print("\nTensor y:")
    print(y)
    
    # Operations
    z = x + y
    print("\nx + y:")
    print(z)
    
    # Matrix multiplication
    result = torch.mm(x, y)
    print("\nMatrix multiplication (x @ y):")
    print(result)


def example_2_autograd():
    """Example 2: Automatic Differentiation"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Automatic Differentiation")
    print("="*60)
    
    # Create tensor with gradient tracking
    x = torch.tensor(2.0, requires_grad=True)
    
    # Define function: y = x^2 + 3x + 1
    y = x**2 + 3*x + 1
    
    print(f"x = {x.item()}")
    print(f"y = x^2 + 3x + 1 = {y.item()}")
    
    # Compute gradient
    y.backward()
    
    print(f"dy/dx = 2x + 3 = {x.grad.item()}")
    print(f"At x=2: dy/dx = {x.grad.item()}")


def example_3_simple_network():
    """Example 3: Simple Neural Network"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Simple Neural Network")
    print("="*60)
    
    # Define a simple 2-layer network
    class SimpleNet(nn.Module):
        def __init__(self):
            super(SimpleNet, self).__init__()
            self.fc1 = nn.Linear(10, 5)
            self.fc2 = nn.Linear(5, 2)
        
        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    # Create model
    model = SimpleNet()
    print("Model architecture:")
    print(model)
    
    # Create sample input
    x = torch.randn(3, 10)  # Batch of 3 samples, 10 features each
    
    # Forward pass
    output = model(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"\nOutput:\n{output}")


def example_4_training_step():
    """Example 4: Single Training Step"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Single Training Step")
    print("="*60)
    
    # Create simple model
    model = nn.Linear(5, 2)
    
    # Create sample data
    x = torch.randn(10, 5)  # 10 samples, 5 features
    y = torch.randint(0, 2, (10,))  # 10 labels (class 0 or 1)
    
    # Define loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    print("Before training:")
    print(f"  Model weight shape: {model.weight.shape}")
    
    # Training step
    for i in range(5):
        # Forward pass
        outputs = model(x)
        loss = criterion(outputs, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"  Step {i+1}: Loss = {loss.item():.4f}")


def example_5_gpu_usage():
    """Example 5: Using GPU if available"""
    print("\n" + "="*60)
    print("EXAMPLE 5: GPU Usage")
    print("="*60)
    
    # Check GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
    
    # Create tensor on device
    x = torch.randn(1000, 1000).to(device)
    y = torch.randn(1000, 1000).to(device)
    
    # Perform computation on device
    z = torch.mm(x, y)
    
    print(f"Result device: {z.device}")
    print(f"Result shape: {z.shape}")


def example_6_save_load():
    """Example 6: Saving and Loading Models"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Save and Load Models")
    print("="*60)
    
    # Create model
    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 2)
    )
    
    print("Original model:")
    print(model)
    
    # Save model
    torch.save(model.state_dict(), '/tmp/model.pth')
    print("\nModel saved to /tmp/model.pth")
    
    # Create new model with same architecture
    loaded_model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 2)
    )
    
    # Load saved weights
    loaded_model.load_state_dict(torch.load('/tmp/model.pth'))
    print("Model loaded successfully!")
    
    # Verify they produce same output
    x = torch.randn(1, 10)
    original_output = model(x)
    loaded_output = loaded_model(x)
    
    print(f"\nOutputs match: {torch.allclose(original_output, loaded_output)}")


def main():
    """Run all examples"""
    print("\n" + "="*70)
    print(" "*15 + "PYTORCH QUICK START EXAMPLES")
    print("="*70)
    
    examples = [
        ("Tensors", example_1_tensors),
        ("Autograd", example_2_autograd),
        ("Simple Network", example_3_simple_network),
        ("Training Step", example_4_training_step),
        ("GPU Usage", example_5_gpu_usage),
        ("Save/Load", example_6_save_load),
    ]
    
    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"\nError in {name}: {e}")
    
    print("\n" + "="*70)
    print(" "*20 + "ALL EXAMPLES COMPLETE!")
    print("="*70)
    print("\nNext Steps:")
    print("1. Read PYTORCH_YOLO_GUIDE.md for comprehensive theory")
    print("2. Run pytorch_basics.py for more detailed examples")
    print("3. Try train_tongue_detector.py for YOLO training")
    print("4. Explore yolo_v1_implementation.py for YOLO from scratch")
    print("="*70 + "\n")


if __name__ == "__main__":
    # Check PyTorch installation
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
    
    # Run examples
    main()
