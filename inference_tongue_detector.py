"""
Inference and Evaluation for Tongue Detection
From the PyTorch and YOLO Guide
"""

import torch
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image


class TongueDetectionInference:
    """Inference and visualization for tongue detection"""
    
    def __init__(self, model_path, conf_threshold=0.25, iou_threshold=0.45):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to trained YOLO model
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        print(f"Model loaded from: {model_path}")
    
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
            print(f"Annotated image saved to: {save_path}")
        
        return annotated_img
    
    def batch_inference(self, image_folder, output_folder):
        """Run inference on multiple images"""
        print(f"Running batch inference on: {image_folder}")
        results = self.model.predict(
            source=image_folder,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            save=True,
            project=output_folder
        )
        print(f"Results saved to: {output_folder}")
        return results
    
    def extract_tongue_features(self, image_path):
        """Extract bounding box and confidence for detected tongues"""
        result = self.detect_tongue(image_path)
        
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                detection = {
                    'bbox': box.xyxy[0].cpu().numpy().tolist(),
                    'confidence': float(box.conf[0]),
                    'class': int(box.cls[0]) if box.cls is not None else 0
                }
                detections.append(detection)
        
        return detections
    
    def display_results(self, image_path):
        """Display detection results with matplotlib"""
        result = self.detect_tongue(image_path)
        annotated_img = result.plot()
        
        # Convert BGR to RGB for matplotlib
        annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(annotated_img_rgb)
        plt.axis('off')
        plt.title('Tongue Detection Result')
        plt.tight_layout()
        plt.show()


class RealtimeTongueDetection:
    """Real-time tongue detection from webcam"""
    
    def __init__(self, model_path, conf_threshold=0.25):
        """
        Initialize real-time detection
        
        Args:
            model_path: Path to trained YOLO model
            conf_threshold: Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        print("Real-time detector initialized")
    
    def run_webcam_detection(self, camera_id=0):
        """Run real-time detection on webcam feed"""
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Starting webcam detection...")
        print("Press 'q' to quit, 's' to save snapshot")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Run detection
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                verbose=False
            )
            
            # Annotate frame
            annotated_frame = results[0].plot()
            
            # Display FPS
            frame_count += 1
            cv2.putText(annotated_frame, f'Frame: {frame_count}', 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 2)
            
            # Display
            cv2.imshow('Tongue Detection - Press Q to quit, S to save', annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                snapshot_path = f'snapshot_{frame_count}.jpg'
                cv2.imwrite(snapshot_path, annotated_frame)
                print(f"Snapshot saved: {snapshot_path}")
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"Webcam detection stopped. Processed {frame_count} frames.")
    
    def run_video_detection(self, video_path, output_path=None):
        """Run detection on a video file"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {video_path}")
        print(f"FPS: {fps}, Resolution: {width}x{height}, Total frames: {total_frames}")
        
        # Setup video writer if output path is provided
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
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
            
            # Write to output video
            if output_path:
                out.write(annotated_frame)
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        if output_path:
            out.release()
            print(f"Output video saved: {output_path}")
        
        print(f"Video processing completed. Processed {frame_count} frames.")


class YOLOEvaluator:
    """Evaluate YOLO model performance"""
    
    def __init__(self, model_path, val_data_yaml):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to trained YOLO model
            val_data_yaml: Path to validation data YAML file
        """
        self.model = YOLO(model_path)
        self.val_data_yaml = val_data_yaml
        print(f"Evaluator initialized with model: {model_path}")
    
    def calculate_map(self):
        """Calculate mAP (mean Average Precision)"""
        print("Calculating mAP...")
        metrics = self.model.val(data=self.val_data_yaml)
        
        results = {
            'mAP50': float(metrics.box.map50),
            'mAP50-95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
        }
        
        print("\nValidation Metrics:")
        for metric, value in results.items():
            print(f"  {metric}: {value:.4f}")
        
        return results
    
    def plot_confusion_matrix(self):
        """Plot confusion matrix"""
        print("Generating confusion matrix...")
        metrics = self.model.val(data=self.val_data_yaml, plots=True)
        print("Confusion matrix saved in runs/detect/val/")
        return metrics
    
    def plot_precision_recall_curve(self):
        """Plot precision-recall curve"""
        print("Generating precision-recall curve...")
        metrics = self.model.val(data=self.val_data_yaml, plots=True)
        print("PR curve saved in runs/detect/val/")
        return metrics
    
    def speed_benchmark(self, image_size=640, num_iterations=100):
        """Benchmark inference speed"""
        import time
        
        print(f"Benchmarking speed (image size: {image_size})...")
        
        # Create dummy data
        dummy_img = torch.randn(1, 3, image_size, image_size)
        
        # Warm up
        for _ in range(10):
            _ = self.model.predict(dummy_img, verbose=False)
        
        # Benchmark
        times = []
        for i in range(num_iterations):
            start = time.time()
            _ = self.model.predict(dummy_img, verbose=False)
            times.append(time.time() - start)
            
            if (i + 1) % 20 == 0:
                print(f"  Progress: {i+1}/{num_iterations}")
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        fps = 1.0 / avg_time
        
        print(f"\nSpeed Benchmark Results:")
        print(f"  Average inference time: {avg_time*1000:.2f} ± {std_time*1000:.2f} ms")
        print(f"  FPS: {fps:.2f}")
        print(f"  Min time: {min(times)*1000:.2f} ms")
        print(f"  Max time: {max(times)*1000:.2f} ms")
        
        return {
            'avg_time_ms': avg_time * 1000,
            'std_time_ms': std_time * 1000,
            'fps': fps,
            'min_time_ms': min(times) * 1000,
            'max_time_ms': max(times) * 1000
        }


def demo_inference():
    """Demonstrate inference capabilities"""
    print("=" * 60)
    print("TONGUE DETECTION INFERENCE DEMO")
    print("=" * 60)
    
    # Example model path (update with your trained model)
    model_path = 'runs/detect/train/weights/best.pt'
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"Model not found at: {model_path}")
        print("Please train a model first using train_tongue_detector.py")
        return
    
    # Initialize detector
    detector = TongueDetectionInference(model_path, conf_threshold=0.25)
    
    print("\nInference capabilities:")
    print("1. Single image detection")
    print("2. Batch image detection")
    print("3. Feature extraction")
    print("4. Real-time webcam detection")
    print("5. Video file detection")
    
    # Example usage (uncomment to use with real images)
    # result = detector.detect_tongue('sample_tongue.jpg')
    # annotated = detector.visualize_detection('sample_tongue.jpg', 'result.jpg')
    # features = detector.extract_tongue_features('sample_tongue.jpg')
    
    print("\nDemo completed!")


def demo_evaluation():
    """Demonstrate evaluation capabilities"""
    print("=" * 60)
    print("MODEL EVALUATION DEMO")
    print("=" * 60)
    
    model_path = 'runs/detect/train/weights/best.pt'
    data_yaml = 'tongue_yolo_dataset/data.yaml'
    
    if not Path(model_path).exists():
        print(f"Model not found at: {model_path}")
        return
    
    evaluator = YOLOEvaluator(model_path, data_yaml)
    
    # Calculate metrics
    metrics = evaluator.calculate_map()
    
    # Speed benchmark
    speed = evaluator.speed_benchmark(image_size=640, num_iterations=100)
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    print("Tongue Detection Inference and Evaluation Module")
    print("=" * 60)
    print("\nThis module provides:")
    print("- Single and batch image inference")
    print("- Real-time webcam detection")
    print("- Video file processing")
    print("- Model evaluation and benchmarking")
    print("\nUsage examples:")
    print("  demo_inference()  # Run inference demo")
    print("  demo_evaluation() # Run evaluation demo")
    print("=" * 60)
    
    # Uncomment to run demos:
    # demo_inference()
    # demo_evaluation()
