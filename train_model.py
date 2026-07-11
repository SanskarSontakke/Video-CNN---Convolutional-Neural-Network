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
import random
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
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3   # Standard starting LR for Adam/AdamW
    weight_decay: float = 5e-4    # L2 regularization to reduce overfitting
    grad_clip: float = 5.0        # Max gradient norm (prevents unstable updates)
    num_workers: int = 8          # Clamped to available CPU cores at runtime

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

        self._initialize_weights()

    def _initialize_weights(self):
        """
        Kaiming (He) initialization for conv layers keeps activation variance
        stable through a ReLU network, giving faster and more reliable
        convergence than PyTorch's default uniform init. BatchNorm starts as an
        identity transform.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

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
    
    def __init__(self, data_dir: str, grid_size: int = 7, num_classes: int = 10,
                 input_size: int = 224, augment: bool = True):
        self.data_dir = Path(data_dir)
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.input_size = input_size
        self.augment = augment

        # Color jitter is a photometric augmentation: it changes pixel values
        # but not object positions, so no bounding-box adjustment is needed.
        # It runs on the CPU during data loading and adds no inference-time cost.
        jitter = [transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)] if augment else []

        # Standard ImageNet normalization
        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            *jitter,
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

        # Load image and annotations
        image = Image.open(img_path).convert('RGB')
        annotations = self._parse_yolo_label(label_path)

        # Random horizontal flip (training only). Mirroring the image also
        # mirrors every box center: x_center -> 1 - x_center. This doubles the
        # effective variety of viewpoints for free and costs nothing at inference.
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            for ann in annotations:
                ann['x'] = 1.0 - ann['x']

        image = self.transform(image)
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
        batch_size = predictions.size(0)
        device = predictions.device
        obj_mask = targets[..., 4] == 1
        noobj_mask = targets[..., 4] == 0

        # ----- Localization loss (cells containing an object) -----
        # The raw network outputs are unbounded, but the decoder squashes the box
        # predictions with sigmoid before drawing them. Training must do the same,
        # otherwise the model optimizes one space and is read in another. Width and
        # height use a square root so a fixed error counts more on small boxes than
        # on large ones (a small object shifting 10px matters more than a large one).
        if obj_mask.sum() > 0:
            pred_xy = torch.sigmoid(predictions[..., 0:2][obj_mask])
            target_xy = targets[..., 0:2][obj_mask]
            pred_wh = torch.sigmoid(predictions[..., 2:4][obj_mask])
            target_wh = targets[..., 2:4][obj_mask]
            xy_loss = self.mse(pred_xy, target_xy)
            wh_loss = self.mse(torch.sqrt(pred_wh + 1e-6), torch.sqrt(target_wh + 1e-6))
            coord_loss = xy_loss + wh_loss
        else:
            coord_loss = torch.zeros((), device=device)

        # ----- Confidence / objectness loss -----
        conf_loss_obj = self.bce(
            predictions[..., 4][obj_mask], targets[..., 4][obj_mask]
        ) if obj_mask.sum() > 0 else torch.zeros((), device=device)

        conf_loss_noobj = self.bce(
            predictions[..., 4][noobj_mask], targets[..., 4][noobj_mask]
        ) if noobj_mask.sum() > 0 else torch.zeros((), device=device)

        # ----- Classification loss -----
        if obj_mask.sum() > 0:
            pred_classes = predictions[..., 5:][obj_mask]
            target_classes = targets[..., 5:][obj_mask].argmax(dim=-1)
            class_loss = self.ce(pred_classes, target_classes)
        else:
            class_loss = torch.zeros((), device=device)

        total = (
            self.lambda_coord * coord_loss +
            conf_loss_obj +
            self.lambda_noobj * conf_loss_noobj +
            class_loss
        )

        # Normalize by batch size so loss magnitude (and the effective learning
        # rate) does not depend on how many images are packed into a batch.
        return {
            'total': total / batch_size,
            'coord': coord_loss / batch_size,
            'conf': (conf_loss_obj + conf_loss_noobj) / batch_size,
            'class': class_loss / batch_size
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
    print(f"   Learning Rate: {CONFIG.learning_rate} (cosine annealing)")
    print(f"   Weight Decay: {CONFIG.weight_decay}")
    print(f"   Workers: {min(CONFIG.num_workers, os.cpu_count() or 1)}")
    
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

    
    # Don't spawn more data-loading workers than the machine has CPU cores
    effective_workers = min(CONFIG.num_workers, os.cpu_count() or 1)
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG.batch_size,
        shuffle=True,
        num_workers=effective_workers,
        pin_memory=(device.type == 'cuda')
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
    
    # Loss, optimizer, and LR scheduler
    criterion = YOLOLoss(num_classes=CONFIG.num_classes)
    # AdamW decouples weight decay from the gradient update (better regularization
    # than plain Adam) at no extra cost.
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CONFIG.learning_rate,
        weight_decay=CONFIG.weight_decay
    )
    # Cosine annealing smoothly lowers the LR toward zero over training, which
    # usually reaches a lower final loss than holding the LR constant.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG.epochs)
    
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
            # Clip gradients so a single large batch can't destabilize training
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG.grad_clip)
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
        print(f"   Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

        # Step the LR schedule once per epoch
        scheduler.step()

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
