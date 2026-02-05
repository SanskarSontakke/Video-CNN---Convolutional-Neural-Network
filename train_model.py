"""
Indoor Objects Detection Training Script
=========================================
Dataset: Kaggle Indoor Objects Detection (10 classes)
Classes: door, openedDoor, cabinetDoor, refrigeratorDoor, window, chair, table, cabinet, sofa/couch, pole

Usage:
1. Download dataset: pip install kagglehub && python -c "import kagglehub; kagglehub.dataset_download('thepbordin/indoor-object-detection')"
2. Extract to: backend/indoor_objects_dataset/
3. Run: python train_model.py
"""

import os
import sys
import time
import json
import glob
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class TrainingConfig:
    # Dataset - will be set dynamically
    dataset_path: str = ""
    
    # Classes (10 classes from the dataset)
    classes: Tuple[str, ...] = (
        "door", "openedDoor", "cabinetDoor", "refrigeratorDoor", 
        "window", "chair", "table", "cabinet", "sofa", "pole"
    )
    num_classes: int = 10
    
    # Training
    epochs: int = 10  # More epochs for better accuracy
    batch_size: int = 32
    learning_rate: float = 1.0  # Very high LR for aggressive learning
    num_workers: int = 12


    
    # Model
    grid_size: int = 7
    input_size: int = 224
    
    # Output
    checkpoint_dir: str = "checkpoints"
    model_name: str = "indoor_objects_detector.pth"

CONFIG = TrainingConfig()

def get_dataset_path():
    """
    Get dataset path - download if needed.

    Uses kagglehub to download the 'indoor-object-detection' dataset.
    This dataset contains images and YOLO-formatted labels for 10 indoor object classes.
    """
    import kagglehub
    print("📥 Checking/downloading dataset from Kaggle...")
    path = kagglehub.dataset_download("thepbordin/indoor-object-detection")
    print(f"📂 Dataset path: {path}")
    return path


# ============================================================
# MODEL (Updated for 10 classes)
# ============================================================

class IndoorObjectDetector(nn.Module):
    def __init__(self, grid_size=7, num_classes=10):
        super().__init__()
        self.S = grid_size
        self.C = num_classes
        self.output_size = 5 + num_classes  # x, y, w, h, conf + classes
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.AdaptiveAvgPool2d((grid_size, grid_size))
        )
        
        self.detector = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, self.output_size, 1)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.detector(x)
        return x.permute(0, 2, 3, 1)  # (B, S, S, 5+C)

# ============================================================
# DATASET (YOLO Format Parser)
# ============================================================

class IndoorObjectsDataset(Dataset):
    """
    Dataset loader for YOLO format annotations.

    Handles loading images and corresponding .txt label files in YOLO format:
    <class_id> <x_center> <y_center> <width> <height>

    All coordinates in the label files are normalized (0-1).
    """
    
    def __init__(self, data_dir: str, grid_size: int = 7, num_classes: int = 10, input_size: int = 224):
        self.data_dir = Path(data_dir)
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.input_size = input_size
        
        # Standard ImageNet normalization
        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Find all images
        self.samples = self._find_samples()
        print(f"📊 Found {len(self.samples)} training samples")
    
    def _find_samples(self) -> List[Tuple[Path, Path]]:
        """
        Find image-label pairs.

        Scans common directory structures to pair images with their labels.
        This robustness helps when the dataset structure varies (flat vs nested).
        """
        samples = []
        
        # Look for images in common folder structures
        image_extensions = ['*.jpg', '*.jpeg', '*.png']
        image_dirs = ['images', 'train/images', 'train', '.']
        
        for img_dir in image_dirs:
            for ext in image_extensions:
                pattern = self.data_dir / img_dir / ext
                for img_path in glob.glob(str(pattern)):
                    img_path = Path(img_path)
                    
                    # Find corresponding label file
                    label_path = self._find_label(img_path)
                    if label_path and label_path.exists():
                        samples.append((img_path, label_path))
        
        return samples
    
    def _find_label(self, img_path: Path) -> Optional[Path]:
        """
        Find label file for an image.

        Checks multiple standard locations for the label file relative to the image:
        1. ../labels/ (Parallel labels directory)
        2. ./ (Same directory)
        3. ../train/labels/ (Nested structure)
        """
        label_name = img_path.stem + '.txt'
        
        # Try different label locations
        label_dirs = [
            img_path.parent.parent / 'labels' / label_name,
            img_path.parent / label_name,
            img_path.parent.parent / 'train' / 'labels' / label_name,
        ]
        
        for label_path in label_dirs:
            if label_path.exists():
                return label_path
        return None
    
    def _parse_yolo_label(self, label_path: Path) -> List[dict]:
        """Parse YOLO format: class_id x_center y_center width height"""
        annotations = []
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        if class_id < self.num_classes:
                            annotations.append({
                                'class_id': class_id,
                                'x': x_center,
                                'y': y_center,
                                'w': width,
                                'h': height
                            })
        except Exception as e:
            pass
        return annotations
    
    def _create_target(self, annotations: List[dict]) -> torch.Tensor:
        """Create target tensor from annotations."""
        target = torch.zeros(self.grid_size, self.grid_size, 5 + self.num_classes)
        
        for ann in annotations:
            x, y, w, h = ann['x'], ann['y'], ann['w'], ann['h']
            class_id = ann['class_id']
            
            # Which grid cell?
            grid_x = int(x * self.grid_size)
            grid_y = int(y * self.grid_size)
            grid_x = min(grid_x, self.grid_size - 1)
            grid_y = min(grid_y, self.grid_size - 1)
            
            # Cell-relative coordinates
            x_cell = x * self.grid_size - grid_x
            y_cell = y * self.grid_size - grid_y
            
            # Set target
            target[grid_y, grid_x, 0] = x_cell
            target[grid_y, grid_x, 1] = y_cell
            target[grid_y, grid_x, 2] = w
            target[grid_y, grid_x, 3] = h
            target[grid_y, grid_x, 4] = 1.0  # Confidence
            target[grid_y, grid_x, 5 + class_id] = 1.0  # Class one-hot
        
        return target
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        
        # Load annotations
        annotations = self._parse_yolo_label(label_path)
        target = self._create_target(annotations)
        
        return image, target

# ============================================================
# LOSS FUNCTION
# ============================================================

class YOLOLoss(nn.Module):
    def __init__(self, num_classes=10, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.mse = nn.MSELoss(reduction='sum')
        self.bce = nn.BCEWithLogitsLoss(reduction='sum')
        self.ce = nn.CrossEntropyLoss(reduction='sum')
    
    def forward(self, predictions, targets):
        obj_mask = targets[..., 4] == 1
        noobj_mask = targets[..., 4] == 0
        
        # Coordinate loss
        coord_loss = self.mse(
            predictions[..., :4][obj_mask],
            targets[..., :4][obj_mask]
        ) if obj_mask.sum() > 0 else torch.tensor(0.0)
        
        # Confidence loss
        conf_loss_obj = self.bce(
            predictions[..., 4][obj_mask],
            targets[..., 4][obj_mask]
        ) if obj_mask.sum() > 0 else torch.tensor(0.0)
        
        conf_loss_noobj = self.bce(
            predictions[..., 4][noobj_mask],
            targets[..., 4][noobj_mask]
        ) if noobj_mask.sum() > 0 else torch.tensor(0.0)
        
        # Class loss
        if obj_mask.sum() > 0:
            pred_classes = predictions[..., 5:][obj_mask]
            target_classes = targets[..., 5:][obj_mask].argmax(dim=-1)
            class_loss = self.ce(pred_classes, target_classes)
        else:
            class_loss = torch.tensor(0.0)
        
        total = (
            self.lambda_coord * coord_loss +
            conf_loss_obj +
            self.lambda_noobj * conf_loss_noobj +
            class_loss
        )
        
        return {
            'total': total,
            'coord': coord_loss,
            'conf': conf_loss_obj + conf_loss_noobj,
            'class': class_loss
        }

# ============================================================
# TRAINING
# ============================================================

def train():
    print("\n" + "="*60)
    print("🚀 INDOOR OBJECTS DETECTION TRAINING")
    print("="*60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"⚡ Device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Get dataset path
    dataset_path = get_dataset_path()
    
    # Config
    print(f"\n📋 Configuration:")
    print(f"   Classes: {CONFIG.num_classes}")
    print(f"   Epochs: {CONFIG.epochs}")
    print(f"   Batch Size: {CONFIG.batch_size}")
    print(f"   Learning Rate: {CONFIG.learning_rate}")
    print(f"   Workers: {CONFIG.num_workers}")
    
    # Dataset
    dataset = IndoorObjectsDataset(
        data_dir=dataset_path,
        grid_size=CONFIG.grid_size,
        num_classes=CONFIG.num_classes,
        input_size=CONFIG.input_size
    )
    
    if len(dataset) == 0:
        print("❌ No samples found! Checking dataset structure...")
        # List what's in the dataset folder
        from pathlib import Path
        p = Path(dataset_path)
        print(f"   Contents of {dataset_path}:")
        for item in p.iterdir():
            print(f"      - {item.name}/ " if item.is_dir() else f"      - {item.name}")
        return

    
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG.batch_size,
        shuffle=True,
        num_workers=CONFIG.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Model
    print(f"\n🧠 Creating model...")
    model = IndoorObjectDetector(
        grid_size=CONFIG.grid_size,
        num_classes=CONFIG.num_classes
    ).to(device)
    
    # Count parameters
    params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {params:,}")
    
    # Loss & Optimizer
    criterion = YOLOLoss(num_classes=CONFIG.num_classes)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG.learning_rate)
    
    # Training
    print(f"\n{'='*60}")
    print("🏋️ TRAINING STARTED")
    print(f"{'='*60}\n")
    
    os.makedirs(CONFIG.checkpoint_dir, exist_ok=True)
    start_time = time.time()
    
    for epoch in range(CONFIG.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_coord = 0.0
        epoch_conf = 0.0
        epoch_class = 0.0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{CONFIG.epochs}", 
                    ncols=100, unit="batch")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            # Forward
            optimizer.zero_grad()
            outputs = model(images)
            losses = criterion(outputs, targets)
            
            # Backward
            losses['total'].backward()
            optimizer.step()
            
            # Accumulate
            epoch_loss += losses['total'].item()
            epoch_coord += losses['coord'].item() if isinstance(losses['coord'], torch.Tensor) else losses['coord']
            epoch_conf += losses['conf'].item() if isinstance(losses['conf'], torch.Tensor) else losses['conf']
            epoch_class += losses['class'].item() if isinstance(losses['class'], torch.Tensor) else losses['class']
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'coord': f"{losses['coord'].item() if isinstance(losses['coord'], torch.Tensor) else 0:.4f}",
            })
        
        # Epoch summary
        num_batches = len(dataloader)
        print(f"\n📊 Epoch {epoch+1} Summary:")
        print(f"   Total Loss: {epoch_loss/num_batches:.4f}")
        print(f"   Coord Loss: {epoch_coord/num_batches:.4f}")
        print(f"   Conf Loss:  {epoch_conf/num_batches:.4f}")
        print(f"   Class Loss: {epoch_class/num_batches:.4f}")
    
    # Save model
    elapsed = time.time() - start_time
    model_path = os.path.join(CONFIG.checkpoint_dir, CONFIG.model_name)
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'grid_size': CONFIG.grid_size,
            'num_classes': CONFIG.num_classes,
            'classes': CONFIG.classes
        }
    }, model_path)
    
    print(f"\n{'='*60}")
    print("✅ TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"⏱️  Time: {elapsed:.1f}s")
    print(f"💾 Model saved: {model_path}")
    print(f"📦 Classes: {', '.join(CONFIG.classes)}")

if __name__ == "__main__":
    train()
