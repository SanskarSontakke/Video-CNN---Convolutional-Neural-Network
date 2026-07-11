"""
Dataset Handler for Object Detection Training

This module handles loading and preprocessing training data with bounding box annotations.

Data Format:
- Images: JPEG/PNG files
- Annotations: JSON file with format:
  {
    "images": [
      {
        "filename": "image1.jpg",
        "annotations": [
          {"x": 100, "y": 150, "width": 50, "height": 60, "label": "Watch"}
        ]
      }
    ]
  }
"""

import os
import json
import random
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms


class ObjectDetectionDataset(Dataset):
    """
    PyTorch Dataset for object detection training.
    
    Converts bounding box annotations to YOLO-style grid format:
    - Divides image into SxS grid
    - Each cell predicts one bounding box if object center falls in it
    - Target tensor shape: (S, S, 5 + C)
    """
    
    def __init__(
        self,
        data_dir: str,
        annotations_file: str,
        grid_size: int = 7,
        num_classes: int = 1,
        image_size: int = 224,
        augment: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Directory containing images
            annotations_file: Path to JSON annotations file
            grid_size: Grid divisions (S x S)
            num_classes: Number of object classes
            image_size: Target image size for model
            augment: Whether to apply data augmentation
        """
        self.data_dir = data_dir
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.image_size = image_size
        self.augment = augment
        
        # Load annotations
        self.samples = self._load_annotations(annotations_file)
        
        # Image transforms. Color jitter (training only) varies brightness,
        # contrast, and saturation without moving objects, so the bounding boxes
        # stay valid and there is no inference-time cost.
        jitter = [transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)] if augment else []
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            *jitter,
            transforms.ToTensor(),
        ])
        
        # Class label mapping
        self.class_to_idx = {"Human": 0}  # Extend for more classes
        
    def _load_annotations(self, annotations_file: str) -> List[Dict]:
        """
        Load annotations and reconcile with images on disk.
        
        Logic:
        1. List all valid images in data_dir
        2. Filter JSON annotations to only include images that exist on disk
        3. Add images from disk that are missing from JSON (with empty annotations)
        """
        # Get all image files on disk
        valid_extensions = ('.jpg', '.jpeg', '.png')
        disk_images = set()
        if os.path.exists(self.data_dir):
            disk_images = {
                f for f in os.listdir(self.data_dir) 
                if f.lower().endswith(valid_extensions)
            }
        
        # Load JSON annotations
        json_samples = []
        if os.path.exists(annotations_file):
            try:
                with open(annotations_file, 'r') as f:
                    data = json.load(f)
                json_samples = data.get("images", [])
            except Exception as e:
                print(f"Warning: Failed to load annotations: {e}")
        
        # Create mapping of filename -> annotations from JSON
        json_mapping = {s["filename"]: s for s in json_samples}
        
        # Final reconciled samples
        reconciled_samples = []
        
        # 1. Add images that are both on disk and in JSON (using JSON data)
        # 2. Add images that are on disk but NOT in JSON (using empty annotations)
        for filename in disk_images:
            if filename in json_mapping:
                reconciled_samples.append(json_mapping[filename])
            else:
                # New image without annotations yet
                reconciled_samples.append({
                    "filename": filename,
                    "annotations": []
                })
        
        # Note: Images in JSON but NOT on disk are implicitly ignored
        # as they won't be in the disk_images loop.
        
        print(f"Dataset reconciled: Found {len(disk_images)} images on disk. "
              f"Matched {len(reconciled_samples)} for training.")
        
        return reconciled_samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single training sample.
        
        Returns:
            image: Tensor of shape (3, 224, 224)
            target: Tensor of shape (S, S, 5 + C)
        """
        sample = self.samples[idx]
        
        # Load image
        image_path = os.path.join(self.data_dir, sample["filename"])
        image = Image.open(image_path).convert("RGB")
        original_w, original_h = image.size
        
        # Apply transforms
        image = self.transform(image)
        
        # Convert annotations to grid format
        target = self._encode_annotations(
            sample["annotations"],
            original_w,
            original_h
        )
        
        return image, target
    
    def _encode_annotations(
        self,
        annotations: List[Dict],
        original_w: int,
        original_h: int
    ) -> torch.Tensor:
        """
        Encode bounding box annotations to YOLO grid format.
        
        This method converts standard bounding boxes (x, y, w, h) into the specific
        SxS grid format required by the YOLO loss function.

        The Logic:
        1. Normalize coordinates to 0-1 range relative to image size
        2. Identify which of the S*S grid cells is responsible for detecting the object
           (based on where the center of the object falls)
        3. Calculate coordinates relative to that specific grid cell

        Args:
            annotations: List of {"x", "y", "width", "height", "label"}
            original_w: Original image width
            original_h: Original image height
        
        Returns:
            Target tensor of shape (S, S, 5 + C) where:
            - S = grid size
            - 5 = (x_cell, y_cell, w_img, h_img, confidence)
            - C = class probabilities
        """
        S = self.grid_size
        C = self.num_classes
        
        # Initialize target: each cell has (x, y, w, h, confidence, class_probs)
        target = torch.zeros((S, S, 5 + C))
        
        for ann in annotations:
            # 1. Normalize box coordinates (relative to whole image 0-1)
            x = ann["x"] / original_w
            y = ann["y"] / original_h
            w = ann["width"] / original_w
            h = ann["height"] / original_h
            
            # 2. Calculate center point of the box
            center_x = x + w / 2
            center_y = y + h / 2
            
            # 3. Determine which grid cell the center falls into
            #    Multiplying by S scales the 0-1 coord to 0-S
            #    The integer part gives the grid index
            grid_x = int(center_x * S)
            grid_y = int(center_y * S)
            
            # Clamp to valid grid indices to avoid out-of-bounds errors
            grid_x = min(grid_x, S - 1)
            grid_y = min(grid_y, S - 1)
            
            # 4. Calculate position relative to the cell top-left corner
            #    This allows the model to predict fine-grained offsets within the cell
            x_cell = center_x * S - grid_x
            y_cell = center_y * S - grid_y
            
            # Get class index
            label = ann.get("label", "Watch")
            class_idx = self.class_to_idx.get(label, 0)
            
            # 5. Set target for this cell (if not already occupied)
            #    Note: Simple YOLO limitation - only one object per cell
            if target[grid_y, grid_x, 4] == 0:  # Check confidence
                target[grid_y, grid_x, 0] = x_cell  # x relative to cell (0-1)
                target[grid_y, grid_x, 1] = y_cell  # y relative to cell (0-1)
                target[grid_y, grid_x, 2] = w       # width (relative to image, 0-1)
                target[grid_y, grid_x, 3] = h       # height (relative to image, 0-1)
                target[grid_y, grid_x, 4] = 1       # confidence (object present = 1)
                target[grid_y, grid_x, 5 + class_idx] = 1  # class one-hot encoding
        
        return target


if __name__ == "__main__":
    # Test loading
    data_dir = "training_data"
    annotations_file = os.path.join(data_dir, "annotations.json")
    
    # Test loading
    dataset = ObjectDetectionDataset(
        data_dir=data_dir,
        annotations_file=annotations_file,
        grid_size=7,
        num_classes=1
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test single sample
    image, target = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Target shape: {target.shape}")
