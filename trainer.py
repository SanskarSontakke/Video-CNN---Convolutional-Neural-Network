"""
Training Module for SimpleCNNObjectDetector

This module implements the training loop with:
- YOLO-inspired loss function
- Learning rate scheduling
- Training progress callbacks for real-time updates
- Model checkpointing

Key Concepts:
- **Multi-Part Loss**: Combines localization, confidence, and classification losses
- **Coordinate Loss**: MSE for (x, y, w, h) predictions
- **Confidence Loss**: BCE for objectness score
- **Classification Loss**: Cross-entropy for class predictions
"""

import os
import time
import json
from typing import Optional, Callable, Dict, Any, List
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import SimpleCNNObjectDetector, create_model
from dataset import ObjectDetectionDataset


@dataclass
class TrainingConfig:
    """Configuration for training."""
    learning_rate: float = 0.001
    batch_size: int = 8
    num_epochs: int = 50
    grid_size: int = 7
    num_classes: int = 1
    
    # Loss weights
    lambda_coord: float = 5.0    # Weight for coordinate loss
    lambda_noobj: float = 0.5    # Weight for no-object confidence loss
    
    # Checkpointing
    save_every: int = 10         # Save checkpoint every N epochs
    checkpoint_dir: str = "checkpoints"


@dataclass
class TrainingProgress:
    """Training progress update sent to frontend."""
    epoch: int
    total_epochs: int
    batch: int
    total_batches: int
    loss: float
    coord_loss: float
    conf_loss: float
    class_loss: float
    learning_rate: float
    elapsed_seconds: float
    images_processed: int = 0       # Images done in current epoch
    total_images: int = 0           # Total images in dataset
    images_per_second: float = 0.0  # Training throughput
    status: str = "training"



class YOLOLoss(nn.Module):
    """
    YOLO-inspired loss function for object detection.
    
    Loss = λ_coord * coord_loss + conf_loss + class_loss
    
    Where:
    - coord_loss: MSE for bounding box coordinates (only for cells with objects)
    - conf_loss: BCE for confidence (object vs no-object)
    - class_loss: Cross-entropy for classification
    """
    
    def __init__(self, grid_size: int = 7, num_classes: int = 1,
                 lambda_coord: float = 5.0, lambda_noobj: float = 0.5):
        super().__init__()
        self.S = grid_size
        self.C = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        
        self.mse = nn.MSELoss(reduction='sum')
        self.bce = nn.BCEWithLogitsLoss(reduction='sum')
        self.ce = nn.CrossEntropyLoss(reduction='sum')
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Calculate YOLO loss.
        
        The loss calculation is divided into three parts:

        1. Coordinate Loss (Localization):
           - Penalizes errors in bounding box position (x, y) and size (w, h).
           - Only calculated for grid cells that actually contain an object.
           - We use square root of w, h to make the loss less sensitive to small
             errors in large boxes vs small boxes.

        2. Confidence Loss (Objectness):
           - Penalizes the 'confidence' score prediction.
           - For object cells: we want confidence -> 1
           - For no-object cells: we want confidence -> 0
           - We down-weight the no-object loss (lambda_noobj) because most cells
             are empty, and we don't want them to overwhelm the training.

        3. Classification Loss:
           - Standard cross-entropy loss for class probabilities.
           - Only calculated for cells containing objects.

        Args:
            predictions: Model output (batch, S, S, 5+C)
            targets: Ground truth (batch, S, S, 5+C)
        
        Returns:
            Dictionary with total loss and component losses
        """
        batch_size = predictions.size(0)
        
        # Split predictions and targets
        pred_xy = predictions[..., 0:2]      # (x, y) center
        pred_wh = predictions[..., 2:4]      # (w, h) size
        pred_conf = predictions[..., 4:5]    # confidence
        pred_class = predictions[..., 5:]    # class probabilities
        
        target_xy = targets[..., 0:2]
        target_wh = targets[..., 2:4]
        target_conf = targets[..., 4:5]
        target_class = targets[..., 5:]
        
        # Create masks to separate cells with objects vs empty cells
        # target_conf is 1 if object present, 0 otherwise
        obj_mask = target_conf > 0.5          # Shape: (batch, S, S, 1)
        noobj_mask = target_conf <= 0.5       # Shape: (batch, S, S, 1)
        
        # ===== COORDINATE LOSS (Localization) =====
        # Only compute for cells with objects (masked by obj_mask)
        coord_loss = torch.tensor(0.0, device=predictions.device)
        if obj_mask.sum() > 0:
            # XY loss: Sum of squared errors for center coordinates
            # We apply sigmoid to predictions to ensure they are in 0-1 range (relative to cell)
            xy_loss = self.mse(
                torch.sigmoid(pred_xy[obj_mask.expand_as(pred_xy)]),
                target_xy[obj_mask.expand_as(target_xy)]
            )
            
            # WH loss: Sum of squared errors for width and height
            # We use square root to stabilize training for boxes of different sizes
            # (small deviation in large box matters less than in small box)
            wh_loss = self.mse(
                torch.sqrt(torch.sigmoid(pred_wh[obj_mask.expand_as(pred_wh)]) + 1e-6),
                torch.sqrt(target_wh[obj_mask.expand_as(target_wh)] + 1e-6)
            )
            
            coord_loss = self.lambda_coord * (xy_loss + wh_loss)
        
        # ===== CONFIDENCE LOSS (Objectness) =====
        # 1. Object confidence loss (for cells WITH objects)
        #    We want the model to predict confidence = 1
        conf_obj_loss = torch.tensor(0.0, device=predictions.device)
        if obj_mask.sum() > 0:
            conf_obj_loss = self.bce(
                pred_conf[obj_mask],
                torch.ones_like(pred_conf[obj_mask])
            )
        
        # 2. No-object confidence loss (for cells WITHOUT objects)
        #    We want the model to predict confidence = 0
        #    This is weighted down (lambda_noobj) because background cells dominate
        conf_noobj_loss = torch.tensor(0.0, device=predictions.device)
        if noobj_mask.sum() > 0:
            conf_noobj_loss = self.lambda_noobj * self.bce(
                pred_conf[noobj_mask],
                torch.zeros_like(pred_conf[noobj_mask])
            )
        
        conf_loss = conf_obj_loss + conf_noobj_loss
        
        # ===== CLASS LOSS (Classification) =====
        # Only compute for cells with objects
        class_loss = torch.tensor(0.0, device=predictions.device)
        if obj_mask.sum() > 0 and self.C > 0:
            # Reshape for cross-entropy
            pred_class_flat = pred_class[obj_mask.squeeze(-1)]  # (N, C)
            target_class_flat = target_class[obj_mask.squeeze(-1)]  # (N, C)
            
            if pred_class_flat.numel() > 0:
                # Convert one-hot to class indices for CrossEntropyLoss
                target_indices = target_class_flat.argmax(dim=-1)
                class_loss = self.ce(pred_class_flat, target_indices)
        
        # Total loss (normalized by batch size)
        total_loss = (coord_loss + conf_loss + class_loss) / batch_size
        
        return {
            "total": total_loss,
            "coord": coord_loss / batch_size,
            "conf": conf_loss / batch_size,
            "class": class_loss / batch_size
        }


class Trainer:
    """
    Handles the complete training loop with progress updates.
    """
    
    def __init__(
        self,
        model: SimpleCNNObjectDetector,
        config: TrainingConfig,
        device: torch.device,
        progress_callback: Optional[Callable[[TrainingProgress], None]] = None
    ):
        self.model = model
        self.config = config
        self.device = device
        self.progress_callback = progress_callback
        
        # Move model to device
        self.model.to(device)
        
        # Loss function
        self.criterion = YOLOLoss(
            grid_size=config.grid_size,
            num_classes=config.num_classes,
            lambda_coord=config.lambda_coord,
            lambda_noobj=config.lambda_noobj
        )
        
        # Optimizer (AdamW adds decoupled weight decay for better generalization)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=5e-4
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=20,
            gamma=0.5
        )
        
        # Training state
        self.current_epoch = 0
        self.is_training = False
        self.should_stop = False
        self.history: List[Dict[str, float]] = []
        
        # Create checkpoint directory
        os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_coord = 0.0
        total_conf = 0.0
        total_class = 0.0
        num_batches = len(dataloader)
        total_images = len(dataloader.dataset)
        images_processed = 0
        
        start_time = time.time()
        
        for batch_idx, (images, targets) in enumerate(dataloader):
            if self.should_stop:
                break
            
            batch_size = images.size(0)
            
            # Use non_blocking for faster GPU transfers
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(images)
            
            # Calculate loss
            losses = self.criterion(predictions, targets)
            
            # Backward pass
            losses["total"].backward()
            # Clip gradients to keep updates stable
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += losses["total"].item()
            total_coord += losses["coord"].item()
            total_conf += losses["conf"].item()
            total_class += losses["class"].item()
            
            # Track images processed
            images_processed += batch_size
            elapsed = time.time() - start_time
            images_per_sec = images_processed / elapsed if elapsed > 0 else 0
            
            # Send progress update
            if self.progress_callback:
                progress = TrainingProgress(
                    epoch=self.current_epoch + 1,
                    total_epochs=self.config.num_epochs,
                    batch=batch_idx + 1,
                    total_batches=num_batches,
                    loss=losses["total"].item(),
                    coord_loss=losses["coord"].item(),
                    conf_loss=losses["conf"].item(),
                    class_loss=losses["class"].item(),
                    learning_rate=self.optimizer.param_groups[0]['lr'],
                    elapsed_seconds=elapsed,
                    images_processed=images_processed,
                    total_images=total_images,
                    images_per_second=round(images_per_sec, 1),
                    status="training"
                )
                self.progress_callback(progress)

        
        # Average losses
        return {
            "loss": total_loss / num_batches,
            "coord_loss": total_coord / num_batches,
            "conf_loss": total_conf / num_batches,
            "class_loss": total_class / num_batches
        }
    
    def train(self, dataloader: DataLoader) -> Dict[str, Any]:
        """
        Run the full training loop.
        
        Returns:
            Training history and final model path
        """
        self.is_training = True
        self.should_stop = False
        self.history = []
        
        start_time = time.time()
        
        print(f"Starting training for {self.config.num_epochs} epochs...")
        print(f"Dataset size: {len(dataloader.dataset)}")
        print(f"Batch size: {self.config.batch_size}")
        print(f"Device: {self.device}")
        
        for epoch in range(self.config.num_epochs):
            if self.should_stop:
                print("Training stopped by user")
                break
            
            self.current_epoch = epoch
            
            # Train one epoch
            epoch_losses = self.train_epoch(dataloader)
            
            # Update learning rate
            self.scheduler.step()
            
            # Record history
            epoch_record = {
                "epoch": epoch + 1,
                **epoch_losses,
                "learning_rate": self.optimizer.param_groups[0]['lr']
            }
            self.history.append(epoch_record)
            
            print(f"Epoch {epoch + 1}/{self.config.num_epochs} - "
                  f"Loss: {epoch_losses['loss']:.4f} - "
                  f"Coord: {epoch_losses['coord_loss']:.4f} - "
                  f"Conf: {epoch_losses['conf_loss']:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % self.config.save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pth")
        
        # Save final model
        final_path = self.save_checkpoint("model_final.pth")
        
        self.is_training = False
        
        # Send completion update
        if self.progress_callback:
            progress = TrainingProgress(
                epoch=self.config.num_epochs,
                total_epochs=self.config.num_epochs,
                batch=0,
                total_batches=0,
                loss=self.history[-1]["loss"] if self.history else 0,
                coord_loss=0,
                conf_loss=0,
                class_loss=0,
                learning_rate=0,
                elapsed_seconds=time.time() - start_time,
                status="completed"
            )
            self.progress_callback(progress)
        
        return {
            "history": self.history,
            "model_path": final_path,
            "total_time": time.time() - start_time
        }
    
    def stop(self):
        """Stop training gracefully."""
        self.should_stop = True
    
    def save_checkpoint(self, filename: str) -> str:
        """Save model checkpoint."""
        path = os.path.join(self.config.checkpoint_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": self.current_epoch,
            "config": asdict(self.config),
            "history": self.history
        }, path)
        print(f"Saved checkpoint: {path}")
        return path
    
    def load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint.get("epoch", 0)
        self.history = checkpoint.get("history", [])
        print(f"Loaded checkpoint from epoch {self.current_epoch}")


def run_training(
    data_dir: str,
    annotations_file: str,
    config: Optional[TrainingConfig] = None,
    progress_callback: Optional[Callable] = None
) -> Dict[str, Any]:
    """
    High-level function to run training.
    
    Args:
        data_dir: Directory containing training images
        annotations_file: Path to annotations JSON
        config: Training configuration
        progress_callback: Function to call with progress updates
    
    Returns:
        Training results
    """
    if config is None:
        config = TrainingConfig()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create dataset and dataloader
    dataset = ObjectDetectionDataset(
        data_dir=data_dir,
        annotations_file=annotations_file,
        grid_size=config.grid_size,
        num_classes=config.num_classes
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0
    )
    
    # Create model and trainer
    model = create_model(
        grid_size=config.grid_size,
        num_classes=config.num_classes
    )
    
    trainer = Trainer(
        model=model,
        config=config,
        device=device,
        progress_callback=progress_callback
    )
    
    # Run training
    results = trainer.train(dataloader)
    
    return results


if __name__ == "__main__":
    # Quick test of training pipeline
    print("=" * 60)
    print("Training Pipeline Test")
    print("=" * 60)
    
    # Create or ensure training data exists
    annotations_file = os.path.join(data_dir, "annotations.json")
    if not os.path.exists(annotations_file):
        print(f"Error: {annotations_file} not found. Please collect/annotate data first.")
        exit(1)
    
    # Configure training
    config = TrainingConfig(
        num_epochs=5,
        batch_size=4,
        learning_rate=0.001
    )
    
    # Run training
    results = run_training(
        data_dir=data_dir,
        annotations_file=annotations_file,
        config=config
    )
    
    print("\n" + "=" * 60)
    print(f"Training completed in {results['total_time']:.1f} seconds")
    print(f"Model saved to: {results['model_path']}")
    print("=" * 60)
