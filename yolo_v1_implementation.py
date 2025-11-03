"""
YOLO v1 Implementation from Scratch
Educational implementation for understanding YOLO architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class YOLOv1(nn.Module):
    """
    YOLO v1 Implementation from Scratch
    
    Architecture:
    - 24 Convolutional layers followed by 2 fully connected layers
    - Input: 448x448x3 image
    - Output: 7x7x30 tensor (for 20 classes, 2 bounding boxes per cell)
    
    Grid: 7x7
    Bounding boxes per cell: 2
    Output per cell: B * 5 + C = 2 * 5 + 20 = 30
      where B=2 (bboxes), each bbox has 5 values (x, y, w, h, confidence)
      and C=20 (class probabilities)
    """
    
    def __init__(self, num_classes=20, grid_size=7, num_boxes=2):
        super(YOLOv1, self).__init__()
        self.num_classes = num_classes
        self.S = grid_size
        self.B = num_boxes
        self.C = num_classes
        
        # Convolutional layers
        self.conv_layers = self._make_conv_layers()
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * 1024, 4096),
            nn.Dropout(0.5),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(4096, self.S * self.S * (self.B * 5 + self.C))
        )
    
    def _make_conv_layers(self):
        """Create convolutional layers following YOLO v1 architecture"""
        layers = []
        
        # Layer 1
        layers.append(nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        
        # Layer 2
        layers.append(nn.Conv2d(64, 192, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        
        # Layers 3-5
        layers.append(nn.Conv2d(192, 128, kernel_size=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.Conv2d(128, 256, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.Conv2d(256, 256, kernel_size=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.Conv2d(256, 512, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        
        # Layers 6-13 (4 iterations of 1x1 and 3x3 convs)
        for _ in range(4):
            layers.append(nn.Conv2d(512, 256, kernel_size=1))
            layers.append(nn.LeakyReLU(0.1, inplace=True))
            layers.append(nn.Conv2d(256, 512, kernel_size=3, padding=1))
            layers.append(nn.LeakyReLU(0.1, inplace=True))
        
        layers.append(nn.Conv2d(512, 512, kernel_size=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.Conv2d(512, 1024, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        
        # Layers 14-20 (2 iterations of 1x1 and 3x3 convs)
        for _ in range(2):
            layers.append(nn.Conv2d(1024, 512, kernel_size=1))
            layers.append(nn.LeakyReLU(0.1, inplace=True))
            layers.append(nn.Conv2d(512, 1024, kernel_size=3, padding=1))
            layers.append(nn.LeakyReLU(0.1, inplace=True))
        
        # Layers 21-24
        layers.append(nn.Conv2d(1024, 1024, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.Conv2d(1024, 1024, kernel_size=3, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        
        layers.append(nn.Conv2d(1024, 1024, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.append(nn.Conv2d(1024, 1024, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 3, 448, 448)
        
        Returns:
            Output tensor of shape (batch_size, S, S, B*5 + C)
        """
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        
        # Reshape to (batch_size, S, S, B*5 + C)
        x = x.view(-1, self.S, self.S, self.B * 5 + self.C)
        
        return x


class YOLOv1Loss(nn.Module):
    """
    YOLO v1 Loss Function
    
    Combines:
    1. Localization loss (coordinates: x, y, w, h)
    2. Confidence loss (objectness score)
    3. Classification loss (class probabilities)
    """
    
    def __init__(self, S=7, B=2, C=20, lambda_coord=5.0, lambda_noobj=0.5):
        super(YOLOv1Loss, self).__init__()
        self.S = S  # Grid size
        self.B = B  # Number of bounding boxes per cell
        self.C = C  # Number of classes
        self.lambda_coord = lambda_coord  # Weight for coordinate loss
        self.lambda_noobj = lambda_noobj  # Weight for no-object confidence loss
    
    def forward(self, predictions, targets):
        """
        Compute YOLO v1 loss
        
        Args:
            predictions: Model predictions (batch_size, S, S, B*5 + C)
            targets: Ground truth (batch_size, S, S, B*5 + C)
        
        Returns:
            Total loss (scalar)
        """
        batch_size = predictions.size(0)
        
        # Extract predictions
        # Coordinates: first B*4 values
        pred_boxes = predictions[..., :self.B*4].contiguous()
        # Confidence: next B values
        pred_conf = predictions[..., self.B*4:self.B*5].contiguous()
        # Classes: last C values
        pred_class = predictions[..., self.B*5:]
        
        # Extract targets
        target_boxes = targets[..., :self.B*4].contiguous()
        target_conf = targets[..., self.B*4:self.B*5].contiguous()
        target_class = targets[..., self.B*5:]
        
        # Reshape for easier computation
        pred_boxes = pred_boxes.view(batch_size, self.S, self.S, self.B, 4)
        target_boxes = target_boxes.view(batch_size, self.S, self.S, self.B, 4)
        pred_conf = pred_conf.view(batch_size, self.S, self.S, self.B)
        target_conf = target_conf.view(batch_size, self.S, self.S, self.B)
        
        # Object mask: cells with objects
        obj_mask = target_conf > 0  # (batch_size, S, S, B)
        noobj_mask = target_conf == 0
        
        # 1. Localization Loss (only for cells with objects)
        # MSE for x, y coordinates
        xy_loss = F.mse_loss(
            pred_boxes[..., :2][obj_mask],
            target_boxes[..., :2][obj_mask],
            reduction='sum'
        ) if obj_mask.sum() > 0 else 0.0
        
        # MSE for sqrt(w), sqrt(h)
        wh_loss = F.mse_loss(
            torch.sqrt(pred_boxes[..., 2:4][obj_mask].clamp(min=0) + 1e-6),
            torch.sqrt(target_boxes[..., 2:4][obj_mask] + 1e-6),
            reduction='sum'
        ) if obj_mask.sum() > 0 else 0.0
        
        coord_loss = self.lambda_coord * (xy_loss + wh_loss)
        
        # 2. Confidence Loss
        # Object confidence loss
        obj_conf_loss = F.mse_loss(
            pred_conf[obj_mask],
            target_conf[obj_mask],
            reduction='sum'
        ) if obj_mask.sum() > 0 else 0.0
        
        # No-object confidence loss
        noobj_conf_loss = self.lambda_noobj * F.mse_loss(
            pred_conf[noobj_mask],
            target_conf[noobj_mask],
            reduction='sum'
        ) if noobj_mask.sum() > 0 else 0.0
        
        conf_loss = obj_conf_loss + noobj_conf_loss
        
        # 3. Classification Loss (only for cells with objects)
        # Use first bbox indicator for class loss
        class_mask = obj_mask[..., 0]  # (batch_size, S, S)
        
        class_loss = F.mse_loss(
            pred_class[class_mask],
            target_class[class_mask],
            reduction='sum'
        ) if class_mask.sum() > 0 else 0.0
        
        # Total loss
        total_loss = coord_loss + conf_loss + class_loss
        
        # Normalize by batch size
        total_loss = total_loss / batch_size
        
        return total_loss


def test_yolov1():
    """Test YOLO v1 implementation"""
    print("=" * 60)
    print("Testing YOLO v1 Implementation")
    print("=" * 60)
    
    # Create model
    model = YOLOv1(num_classes=20, grid_size=7, num_boxes=2)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    batch_size = 4
    input_tensor = torch.randn(batch_size, 3, 448, 448)
    print(f"\nInput shape: {input_tensor.shape}")
    
    output = model(input_tensor)
    print(f"Output shape: {output.shape}")
    print(f"Expected shape: ({batch_size}, 7, 7, 30)")
    
    # Test loss function
    criterion = YOLOv1Loss(S=7, B=2, C=20)
    target = torch.zeros_like(output)  # Dummy target
    
    loss = criterion(output, target)
    print(f"\nLoss: {loss.item():.4f}")
    
    # Test backward pass
    loss.backward()
    print("\nBackward pass successful!")
    
    print("\n" + "=" * 60)
    print("YOLO v1 Implementation Test Complete!")
    print("=" * 60)


if __name__ == "__main__":
    test_yolov1()
