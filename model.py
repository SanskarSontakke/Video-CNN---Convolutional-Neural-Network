"""
SimpleCNNObjectDetector - A Custom Object Detection Model from Scratch

This module implements a simplified YOLO-like architecture to understand
the internals of Convolutional Neural Networks for object detection.

Architecture Overview:
- Input: 224x224x3 RGB image
- Output: SxSx(5+C) tensor where:
  - S = Grid size (7x7 = 49 cells)
  - 5 = Bounding box params (x, y, w, h, confidence)
  - C = Number of classes (1 for "Watch" in this demo)

Author: Educational Implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNNObjectDetector(nn.Module):
    """
    A simple CNN-based object detector inspired by YOLO v1 architecture.
    
    Key Concepts Explained:
    -----------------------
    
    1. CONVOLUTION (Conv2d):
       - Think of it as a "sliding window" that scans across the image
       - Each filter learns to detect specific features (edges, textures, shapes)
       - Parameters: (in_channels, out_channels, kernel_size)
       - Example: Conv2d(3, 32, 3) means:
         * Input has 3 channels (RGB)
         * Output will have 32 channels (32 different feature maps)
         * 3x3 kernel size (the sliding window is 3x3 pixels)
    
    2. MAXPOOL (MaxPool2d):
       - Reduces the spatial dimensions (width & height) by half
       - Takes the maximum value in each 2x2 region
       - Purpose: Makes the network more robust to small translations
       - Also reduces computation for subsequent layers
    
    3. ReLU (Rectified Linear Unit):
       - Activation function: f(x) = max(0, x)
       - Introduces non-linearity (without it, stacked layers = single layer)
       - Helps the network learn complex patterns
    
    4. BATCH NORMALIZATION:
       - Normalizes the output of each layer
       - Speeds up training and helps with gradient flow
       - Acts as a regularizer to prevent overfitting
    """
    
    def __init__(self, grid_size: int = 7, num_classes: int = 1):
        """
        Initialize the object detection network.
        
        Args:
            grid_size: The image will be divided into SxS grid (default 7x7)
            num_classes: Number of object classes to detect (default 1 for "Watch")
        """
        super(SimpleCNNObjectDetector, self).__init__()
        
        self.S = grid_size  # Grid size (S x S)
        self.C = num_classes  # Number of classes
        self.B = 1  # Number of bounding boxes per cell (simplified to 1)
        
        # Output size per cell: 5 (x, y, w, h, confidence) + C (class probabilities)
        self.output_per_cell = 5 + self.C
        
        # ===============================================================
        # FEATURE EXTRACTION LAYERS (The "Eyes" of the Network)
        # ===============================================================
        
        # ----- CONV BLOCK 1 -----
        # Input: 224x224x3 (RGB image)
        # This layer learns to detect LOW-LEVEL features like:
        # - Edges (horizontal, vertical, diagonal)
        # - Color gradients
        # - Simple textures
        self.conv1 = nn.Conv2d(
            in_channels=3,      # RGB input (3 channels)
            out_channels=32,    # Learn 32 different feature filters
            kernel_size=3,      # 3x3 sliding window
            stride=1,           # Move 1 pixel at a time
            padding=1           # Add 1px border to preserve dimensions
        )
        # BatchNorm stabilizes training by normalizing activations
        self.bn1 = nn.BatchNorm2d(32)
        # After conv1: 224x224x32
        # After maxpool: 112x112x32
        
        # ----- CONV BLOCK 2 -----
        # Input: 112x112x32
        # This layer combines low-level features to detect MID-LEVEL patterns:
        # - Corners and junctions
        # - Simple shapes (circles, rectangles)
        # - Texture patterns
        self.conv2 = nn.Conv2d(
            in_channels=32,     # Input from previous layer
            out_channels=64,    # Double the feature maps
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(64)
        # After conv2: 112x112x64
        # After maxpool: 56x56x64
        
        # ----- CONV BLOCK 3 -----
        # Input: 56x56x64
        # This layer detects HIGH-LEVEL features:
        # - Object parts (watch face, straps, hands)
        # - Complex textures and patterns
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn3 = nn.BatchNorm2d(128)
        # After conv3: 56x56x128
        # After maxpool: 28x28x128
        
        # ----- CONV BLOCK 4 -----
        # Input: 28x28x128
        # This layer combines everything to understand OBJECT-LEVEL semantics:
        # - Complete object shapes
        # - Spatial relationships between parts
        # - Class-specific features
        self.conv4 = nn.Conv2d(
            in_channels=128,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn4 = nn.BatchNorm2d(256)
        # After conv4: 28x28x256
        # After maxpool: 14x14x256
        
        # ----- ADDITIONAL CONV to reduce to 7x7 -----
        # Input: 14x14x256
        # One more layer to get us to our target 7x7 grid
        self.conv5 = nn.Conv2d(
            in_channels=256,
            out_channels=512,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn5 = nn.BatchNorm2d(512)
        # After conv5: 14x14x512
        # After maxpool: 7x7x512
        
        # MaxPooling layer - reused throughout
        # Kernel 2x2, stride 2 = halves the spatial dimensions
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ===============================================================
        # DETECTION HEAD (The "Brain" that makes predictions)
        # ===============================================================
        
        # Flatten 7x7x512 = 25088 features
        # Map to intermediate representation
        self.fc1 = nn.Linear(7 * 7 * 512, 4096)
        self.dropout = nn.Dropout(0.5)  # Prevent overfitting
        
        # Final layer: Output S*S*(5+C) values
        # For 7x7 grid with 1 class: 7*7*6 = 294 outputs
        self.fc2 = nn.Linear(4096, self.S * self.S * self.output_per_cell)

        # Initialize weights for faster, more stable convergence
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Apply sensible weight initialization.

        Convolutional layers use Kaiming (He) initialization, which is the
        recommended scheme for ReLU networks: it keeps the variance of
        activations roughly constant across layers so gradients neither vanish
        nor explode early in training. BatchNorm layers start as an identity
        transform, and linear layers use a small normal distribution.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
        
        Returns:
            Output tensor of shape (batch_size, S, S, 5+C)
            
        Visual representation of the forward pass:
        
        Input Image (224x224x3)
               │
               ▼
        ┌─────────────┐
        │   Conv1     │ → 32 filters detect edges
        │   + ReLU    │
        │   + Pool    │ → 112x112x32
        └─────────────┘
               │
               ▼
        ┌─────────────┐
        │   Conv2     │ → 64 filters detect patterns
        │   + ReLU    │
        │   + Pool    │ → 56x56x64
        └─────────────┘
               │
               ▼
        ┌─────────────┐
        │   Conv3     │ → 128 filters detect parts
        │   + ReLU    │
        │   + Pool    │ → 28x28x128
        └─────────────┘
               │
               ▼
        ┌─────────────┐
        │   Conv4     │ → 256 filters detect objects
        │   + ReLU    │
        │   + Pool    │ → 14x14x256
        └─────────────┘
               │
               ▼
        ┌─────────────┐
        │   Conv5     │ → 512 filters high-level features
        │   + ReLU    │
        │   + Pool    │ → 7x7x512
        └─────────────┘
               │
               ▼
        ┌─────────────┐
        │   Flatten   │ → 25088 features
        │   + FC      │ → 4096 neurons
        │   + FC      │ → S*S*(5+C) outputs
        └─────────────┘
               │
               ▼
        Output Grid (7x7x6)
        Each cell predicts: [x, y, w, h, confidence, class_prob]
        """
        
        # ===== CONVOLUTIONAL LAYERS =====
        
        # Block 1: Initial feature extraction
        # Conv2d slides 32 different 3x3 filters across the image
        # Each filter produces a "feature map" highlighting specific patterns
        x = self.conv1(x)           # Shape: (batch, 32, 224, 224)
        x = self.bn1(x)             # Normalize for stable training
        x = F.relu(x)               # Apply non-linearity: negative values → 0
        x = self.pool(x)            # Shape: (batch, 32, 112, 112) - halved!
        
        # Block 2: Combine low-level features
        x = self.conv2(x)           # Shape: (batch, 64, 112, 112)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)            # Shape: (batch, 64, 56, 56)
        
        # Block 3: Build mid-level representations
        x = self.conv3(x)           # Shape: (batch, 128, 56, 56)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)            # Shape: (batch, 128, 28, 28)
        
        # Block 4: High-level feature extraction
        x = self.conv4(x)           # Shape: (batch, 256, 28, 28)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.pool(x)            # Shape: (batch, 256, 14, 14)
        
        # Block 5: Final convolutional processing
        x = self.conv5(x)           # Shape: (batch, 512, 14, 14)
        x = self.bn5(x)
        x = F.relu(x)
        x = self.pool(x)            # Shape: (batch, 512, 7, 7)
        
        # ===== FULLY CONNECTED LAYERS =====
        
        # Flatten: Convert 3D feature maps to 1D vector
        # 7 * 7 * 512 = 25,088 features per image
        x = x.view(x.size(0), -1)   # Shape: (batch, 25088)
        
        # FC1: Learn complex combinations of features
        x = self.fc1(x)             # Shape: (batch, 4096)
        x = F.relu(x)
        x = self.dropout(x)         # Randomly zero 50% during training
        
        # FC2: Final prediction layer
        x = self.fc2(x)             # Shape: (batch, S*S*(5+C))
        
        # Reshape to grid format: (batch, S, S, 5+C)
        # Each cell in the grid predicts bounding box + class
        x = x.view(-1, self.S, self.S, self.output_per_cell)
        
        return x
    
    def decode_predictions(self, output: torch.Tensor, confidence_threshold: float = 0.5):
        """
        Convert raw network output to bounding box predictions.
        
        Decodes the SxS grid output back into image coordinates.

        The Process:
        1. Iterate through every grid cell (i, j)
        2. Check confidence score (sigmoid(cell[4]))
        3. If confidence > threshold:
           - Retrieve relative box coordinates (x_cell, y_cell)
           - Convert to absolute image coordinates: x = (j + x_cell) / S
           - Retrieve width/height
           - Identify class with highest probability

        Args:
            output: Network output of shape (batch, S, S, 5+C)
            confidence_threshold: Minimum confidence to consider a detection
        
        Returns:
            List of detections, each containing:
            - 'bbox': [x, y, width, height] in relative coordinates (0-1)
            - 'confidence': Detection confidence score
            - 'class_id': Predicted class index
            - 'label': Class label string
        
        Note: Coordinates are relative to the image size (0-1 range)
        To get pixel coordinates, multiply by image width/height.
        """
        batch_size = output.size(0)
        detections = []
        
        # 10 class labels for indoor objects
        class_labels = [
            'door', 'openedDoor', 'cabinetDoor', 'refrigeratorDoor',
            'window', 'chair', 'table', 'cabinet', 'sofa', 'pole'
        ]
        
        for b in range(batch_size):
            image_detections = []
            
            for i in range(self.S):
                for j in range(self.S):
                    cell = output[b, i, j]
                    
                    # Extract predictions from cell
                    # cell[0:4] = x, y, w, h (relative to cell)
                    # cell[4] = confidence
                    # cell[5:] = class probabilities
                    
                    confidence = torch.sigmoid(cell[4]).item()
                    
                    if confidence > confidence_threshold:
                        # Get bounding box (relative to cell)
                        # Apply sigmoid to x, y to keep in 0-1 range
                        x_cell = torch.sigmoid(cell[0]).item()
                        y_cell = torch.sigmoid(cell[1]).item()
                        
                        # Width and height are predicted as sqrt values
                        # This helps with training stability
                        w = torch.sigmoid(cell[2]).item()
                        h = torch.sigmoid(cell[3]).item()
                        
                        # Convert from cell-relative to image-relative
                        # Formula: (Grid Index + Offset) / Total Grids
                        x = (j + x_cell) / self.S
                        y = (i + y_cell) / self.S
                        
                        # Get class prediction
                        class_probs = torch.softmax(cell[5:], dim=0)
                        class_id = torch.argmax(class_probs).item()
                        class_prob = class_probs[class_id].item()
                        
                        image_detections.append({
                            'bbox': [x, y, w, h],  # center_x, center_y, width, height
                            'confidence': confidence * class_prob,
                            'class_id': class_id,
                            'label': class_labels[class_id] if class_id < len(class_labels) else f'class_{class_id}'
                        })
            
            detections.append(image_detections)
        
        return detections


# ===============================================================
# UTILITY FUNCTIONS
# ===============================================================

def create_model(grid_size: int = 7, num_classes: int = 1) -> SimpleCNNObjectDetector:
    """
    Factory function to create a new model instance.
    
    Args:
        grid_size: Grid divisions (default 7 for 7x7)
        num_classes: Number of detection classes
    
    Returns:
        Initialized SimpleCNNObjectDetector
    """
    model = SimpleCNNObjectDetector(grid_size=grid_size, num_classes=num_classes)
    return model


class IndoorObjectDetector(nn.Module):
    """
    Simplified object detector for indoor objects (10 classes).
    Uses same architecture as the training script for compatibility.
    """
    
    def __init__(self, grid_size=7, num_classes=10):
        super().__init__()
        self.S = grid_size
        self.C = num_classes
        self.output_size = 5 + num_classes  # x, y, w, h, conf + classes
        
        # 10 class labels for indoor objects
        self.class_labels = [
            'door', 'openedDoor', 'cabinetDoor', 'refrigeratorDoor',
            'window', 'chair', 'table', 'cabinet', 'sofa', 'pole'
        ]
        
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
        """Kaiming initialization for conv layers, identity init for BatchNorm."""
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
    
    def decode_predictions(self, output, confidence_threshold=0.5):
        """
        Decode model output to bounding boxes with class labels.

        See SimpleCNNObjectDetector.decode_predictions for detailed logic.
        This implementation is identical but uses the class-specific labels.
        """
        output = output.cpu() if output.is_cuda else output
        batch_size = output.size(0)
        detections = []
        
        for b in range(batch_size):
            image_detections = []
            for i in range(self.S):
                for j in range(self.S):
                    cell = output[b, i, j]
                    confidence = torch.sigmoid(cell[4]).item()
                    
                    if confidence > confidence_threshold:
                        x_cell = torch.sigmoid(cell[0]).item()
                        y_cell = torch.sigmoid(cell[1]).item()
                        w = torch.sigmoid(cell[2]).item()
                        h = torch.sigmoid(cell[3]).item()

                        # Convert to global image coordinates
                        x = (j + x_cell) / self.S
                        y = (i + y_cell) / self.S
                        
                        class_probs = torch.softmax(cell[5:], dim=0)
                        class_id = torch.argmax(class_probs).item()
                        class_prob = class_probs[class_id].item()
                        
                        image_detections.append({
                            'bbox': [x, y, w, h],
                            'confidence': confidence * class_prob,
                            'class_id': class_id,
                            'label': self.class_labels[class_id] if class_id < len(self.class_labels) else f'class_{class_id}'
                        })
            detections.append(image_detections)
        return detections


def create_indoor_model(grid_size: int = 7, num_classes: int = 10) -> IndoorObjectDetector:
    """Create the IndoorObjectDetector model for 10 classes."""
    return IndoorObjectDetector(grid_size=grid_size, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    """
    Count the total number of trainable parameters.
    
    A typical CNN for object detection has millions of parameters.
    Our simplified model has fewer but is still capable of learning.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test to verify the model architecture
    print("=" * 60)
    print("SimpleCNNObjectDetector - Architecture Test")
    print("=" * 60)
    
    # Create model
    model = create_model(grid_size=7, num_classes=1)
    print(f"\n✓ Model created successfully!")
    print(f"  - Grid size: 7x7")
    print(f"  - Classes: 1 (Watch)")
    print(f"  - Trainable parameters: {count_parameters(model):,}")
    
    # Test forward pass
    print(f"\n✓ Testing forward pass...")
    dummy_input = torch.randn(1, 3, 224, 224)  # Batch of 1, RGB, 224x224
    output = model(dummy_input)
    print(f"  - Input shape:  {dummy_input.shape}")
    print(f"  - Output shape: {output.shape}")
    print(f"  - Expected:     (1, 7, 7, 6)")
    
    # Verify output shape
    assert output.shape == (1, 7, 7, 6), "Output shape mismatch!"
    print(f"\n✓ All tests passed! Model is ready for training.")
    print("=" * 60)

