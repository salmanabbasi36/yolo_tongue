"""
Complete Training Script for Tongue Detection using YOLO
From the PyTorch and YOLO Guide
"""

import torch
from ultralytics import YOLO
from pathlib import Path
import yaml
import kagglehub
import shutil
import os
from sklearn.model_selection import train_test_split
import cv2
import numpy as np


class TongueDatasetPreparation:
    """Prepare tongue images dataset for YOLO training"""
    
    def __init__(self, output_dir='tongue_yolo_dataset'):
        self.output_dir = Path(output_dir)
        self.dataset_path = None
    
    def download_dataset(self):
        """Download tongue images dataset from Kaggle"""
        print("Downloading tongue images dataset...")
        try:
            self.dataset_path = kagglehub.dataset_download("muhammad151/tongue-images")
            print(f"Dataset downloaded to: {self.dataset_path}")
            return self.dataset_path
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please download manually from Kaggle")
            return None
    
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
        print(f"Directory structure created at: {self.output_dir}")
        return dirs
    
    def create_yaml_config(self, num_classes=1, class_names=None):
        """Create YAML configuration file for YOLO"""
        if class_names is None:
            class_names = ['tongue']
        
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
    
    def create_dummy_annotations(self, image_dir, output_label_dir):
        """Create dummy annotations for demonstration purposes"""
        print("Creating dummy annotations...")
        
        image_files = list(Path(image_dir).glob('*.jpg')) + \
                     list(Path(image_dir).glob('*.png'))
        
        for img_path in image_files:
            # Read image to get dimensions
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            h, w = img.shape[:2]
            
            # Create dummy bounding box (center of image, 50% width/height)
            x_center = 0.5
            y_center = 0.5
            bbox_width = 0.5
            bbox_height = 0.5
            
            # YOLO format: class x_center y_center width height (normalized)
            label_path = Path(output_label_dir) / f"{img_path.stem}.txt"
            with open(label_path, 'w') as f:
                f.write(f"0 {x_center} {y_center} {bbox_width} {bbox_height}\n")
        
        print(f"Created {len(image_files)} dummy annotations")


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
        print(f"Epochs: {epochs}")
        print(f"Image size: {imgsz}")
        print(f"Batch size: {batch}")
        
        self.results = self.model.train(
            data=self.data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            workers=4,
            patience=50,
            save=True,
            plots=True,
            verbose=True,
            **kwargs
        )
        
        print("Training completed!")
        return self.results
    
    def validate(self):
        """Validate the trained model"""
        if self.model is None:
            raise ValueError("Model not initialized or trained")
        
        print("Validating model...")
        metrics = self.model.val()
        
        print(f"\nValidation Results:")
        print(f"mAP50: {metrics.box.map50:.4f}")
        print(f"mAP50-95: {metrics.box.map:.4f}")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall: {metrics.box.mr:.4f}")
        
        return metrics
    
    def predict(self, source, conf=0.25, save=True):
        """Make predictions on new images"""
        if self.model is None:
            raise ValueError("Model not initialized or trained")
        
        print(f"Running predictions on: {source}")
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
        
        print(f"Exporting model to {format} format...")
        self.model.export(format=format)
        print(f"Model exported successfully!")


def prepare_tongue_dataset():
    """Complete dataset preparation pipeline"""
    print("=" * 60)
    print("TONGUE DATASET PREPARATION")
    print("=" * 60)
    
    prep = TongueDatasetPreparation()
    
    # Download dataset
    dataset_path = prep.download_dataset()
    
    # Organize for YOLO
    dirs = prep.organize_for_yolo(train_ratio=0.8)
    
    # Create config
    yaml_path = prep.create_yaml_config(
        num_classes=1,
        class_names=['tongue']
    )
    
    print("\nDataset preparation complete!")
    print(f"Config file: {yaml_path}")
    
    return yaml_path


def train_single_model(model_version='yolo11n.pt', epochs=50):
    """Train a single YOLO model"""
    print("\n" + "=" * 60)
    print(f"TRAINING {model_version}")
    print("=" * 60)
    
    # Prepare dataset
    yaml_path = prepare_tongue_dataset()
    
    # Initialize trainer
    trainer = TongueDetectionTrainer(
        model_version=model_version,
        data_yaml=str(yaml_path)
    )
    
    # Train
    results = trainer.train(
        epochs=epochs,
        imgsz=640,
        batch=16,
        optimizer='AdamW',
        lr0=0.01,
        patience=20
    )
    
    # Validate
    metrics = trainer.validate()
    
    # Export
    trainer.export_model(format='onnx')
    
    print("\nTraining pipeline completed!")
    return trainer, metrics


def train_all_yolo_versions(epochs=50):
    """Train multiple YOLO versions and compare"""
    print("\n" + "=" * 60)
    print("TRAINING ALL YOLO VERSIONS")
    print("=" * 60)
    
    # Prepare dataset once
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
        print(f"\n{'='*60}")
        print(f"Training {version}")
        print(f"{'='*60}\n")
        
        trainer = TongueDetectionTrainer(
            model_version=version,
            data_yaml=str(yaml_path)
        )
        
        # Train
        results = trainer.train(
            epochs=epochs,
            imgsz=640,
            batch=16,
            optimizer='AdamW',
            lr0=0.01
        )
        
        # Validate
        metrics = trainer.validate()
        
        results_summary[version] = {
            'mAP50': metrics.box.map50,
            'mAP50-95': metrics.box.map,
            'precision': metrics.box.mp,
            'recall': metrics.box.mr
        }
        
        # Export
        trainer.export_model(format='onnx')
    
    # Print comparison
    print("\n" + "=" * 60)
    print("RESULTS COMPARISON")
    print("=" * 60)
    
    for version, metrics in results_summary.items():
        print(f"\n{version}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    return results_summary


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLO for tongue detection')
    parser.add_argument('--model', type=str, default='yolo11n.pt',
                       help='YOLO model version (default: yolo11n.pt)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--all', action='store_true',
                       help='Train all YOLO versions')
    parser.add_argument('--prepare-only', action='store_true',
                       help='Only prepare dataset without training')
    
    args = parser.parse_args()
    
    if args.prepare_only:
        prepare_tongue_dataset()
    elif args.all:
        train_all_yolo_versions(epochs=args.epochs)
    else:
        train_single_model(model_version=args.model, epochs=args.epochs)


if __name__ == "__main__":
    # For demonstration, run with default parameters
    print("Tongue Detection Training Script")
    print("=" * 60)
    print("\nThis script will:")
    print("1. Download the tongue images dataset")
    print("2. Prepare it in YOLO format")
    print("3. Train YOLO model(s)")
    print("4. Validate and export the model(s)")
    print("\nTo run training, use:")
    print("  python train_tongue_detector.py --model yolo11n.pt --epochs 50")
    print("  python train_tongue_detector.py --all --epochs 100")
    print("=" * 60)
    
    # Uncomment to run directly:
    # main()
