# INTR Codebase Explanation: Complete Architecture and Flow

## Overview
INTR (Interpretable Transformer) is a fine-grained image classification model that uses a transformer architecture. The key innovation is that **each query in the decoder corresponds to one class**, allowing the model to learn class-specific features and provide interpretable attention maps.

---

## 📁 File Structure and Responsibilities

### **Core Model Files**

#### 1. `models/intr.py` - Main Model Architecture
**Purpose**: Defines the complete INTR model and loss function.

**Key Components**:
- **`INTR` class** (lines 23-75): The main model
  - Combines backbone, transformer, and classification head
  - `query_embed`: Learnable embeddings for each class (one per query)
  - `presence_vector`: Linear layer that outputs logits for each query/class
  - **Forward pass flow**:
    1. Image → Backbone → Feature maps
    2. Features → Transformer Encoder → Encoded features
    3. Class queries + Encoded features → Transformer Decoder → Class-specific features
    4. Class features → Classification head → Logits

- **`SetCriterion` class** (lines 78-114): Loss computation
  - Uses Cross-Entropy loss for classification
  - Compares predicted logits with ground truth labels

#### 2. `models/backbone.py` - Feature Extraction
**Purpose**: Extracts visual features from images using ResNet.

**Key Components**:
- **`Backbone` class**: Wraps ResNet (default: ResNet50)
  - Uses frozen BatchNorm for stability
  - Returns feature maps from the last convolutional layer
  - Output shape: `[batch, 2048, H, W]` (for ResNet50)

- **`Joiner` class**: Combines backbone with positional encoding
  - Adds spatial position information to features

**Flow**: Image → ResNet → Feature Map + Position Embeddings

#### 3. `models/transformer.py` - Transformer Architecture
**Purpose**: Implements encoder-decoder transformer architecture.

**Key Components**:
- **`TransformerEncoder`**: Processes image features
  - Self-attention on image patches
  - Output: Enhanced feature representation
  
- **`TransformerDecoder`**: Processes class queries
  - Cross-attention: Each query attends to image features
  - **Key**: Each query learns to find its corresponding class in the image
  - Multi-head attention produces attention scores for visualization

**Flow**: 
```
Feature Map → Encoder → Encoded Features
                                      ↓
Class Queries → Decoder (Cross-Attention) → Class-Specific Features
```

#### 4. `models/position_encoding.py` - Spatial Information
**Purpose**: Adds positional information to features.

**Types**:
- **`PositionEmbeddingSine`**: Sinusoidal position encoding (default)
- **`PositionEmbeddingLearned`**: Learnable position embeddings

**Why needed**: Transformers need to know spatial relationships since they process sequences.

---

### **Dataset Files**

#### 5. `datasets/build.py` - Dataset Loading
**Purpose**: Builds PyTorch datasets for training/evaluation.

**Key Features**:
- Uses `ImageFolder` structure: `dataset_name/train/class_name/images.jpg`
- `CreateImageFolder` class: Custom dataset that returns:
  - Image tensor
  - Target dict with `file_name` and `image_label`
- Applies transforms (resize, normalize, augmentation)

#### 6. `datasets/transforms.py` - Image Preprocessing
**Purpose**: Defines image transformations.

**Operations**:
- **Training**: Random resize, horizontal flip, crop
- **Validation/Test**: Fixed resize to 800px max
- Normalization using ImageNet statistics

---

### **Training/Evaluation Files**

#### 7. `main.py` - Main Training Script
**Purpose**: Orchestrates training and evaluation pipeline.

**Main Flow**:
```
1. Parse arguments
2. Build model and criterion
3. Build datasets (train/val)
4. Create data loaders
5. Setup optimizer and LR scheduler
6. Load checkpoint (if resuming)
7. Training loop:
   - Train one epoch
   - Evaluate on validation set
   - Save checkpoint
   - Log statistics
```

**Key Functions**:
- `get_args_parser()`: Defines all command-line arguments
- `main()`: Executes the full training/evaluation pipeline

#### 8. `engine.py` - Training/Evaluation Logic
**Purpose**: Contains training and evaluation loops.

**Functions**:
- **`train_one_epoch()`**:
  - Sets model to training mode
  - Iterates through batches
  - Forward pass → Loss computation → Backward pass
  - Updates optimizer
  - Logs metrics (loss, accuracy)

- **`evaluate()`**:
  - Sets model to evaluation mode
  - Computes loss and accuracy on validation/test set
  - No gradient computation (faster)

---

### **Utility Files**

#### 9. `util/misc.py` - Helper Functions
**Purpose**: Utility functions for:
- Distributed training support
- Metric logging (`MetricLogger`)
- Accuracy calculation
- Model checkpointing
- Data collation

#### 10. `run_demo.py` - Demo Script
**Purpose**: Single-image inference and visualization.

**Flow**:
1. Load a single image
2. Preprocess it
3. Load trained model
4. Run inference
5. Extract prediction and attention maps
6. Visualize attention heatmaps
7. Save results

---

## 🔄 Complete Code Flow

### **Training Flow**

```
1. main.py starts
   ↓
2. Parse arguments (dataset path, num_queries, etc.)
   ↓
3. build_model(args) [models/__init__.py]
   ↓
4. build() [models/intr.py]
   ├─→ build_backbone() → ResNet50 with position encoding
   ├─→ build_transformer() → Encoder-Decoder
   └─→ Create INTR model + SetCriterion
   ↓
5. build_dataset() [datasets/__init__.py]
   ├─→ CreateImageFolder with transforms
   └─→ Returns PyTorch Dataset
   ↓
6. Create DataLoader
   ↓
7. Training Loop [engine.py]
   For each epoch:
   ├─→ For each batch:
   │   ├─→ Load images → Apply transforms
   │   ├─→ Forward pass:
   │   │   ├─→ Backbone: Image → Features [B, 2048, H, W]
   │   │   ├─→ Input Projection: [B, 2048, H, W] → [B, 256, H, W]
   │   │   ├─→ Encoder: Self-attention on features
   │   │   ├─→ Decoder: Class queries cross-attend to features
   │   │   └─→ Classification: Queries → Logits [B, num_classes]
   │   ├─→ Loss: Cross-Entropy(predicted_logits, true_labels)
   │   ├─→ Backward pass
   │   └─→ Update weights
   ├─→ Evaluate on validation set
   └─→ Save checkpoint
```

### **Inference Flow (Demo)**

```
1. run_demo.py starts
   ↓
2. Load single image → Preprocess
   ↓
3. Load trained model checkpoint
   ↓
4. Model forward pass:
   ├─→ Image → Backbone → Features
   ├─→ Features → Transformer → Encoded features
   ├─→ Class queries (200 for CUB dataset) + Features → Decoder
   │   └─→ Each query cross-attends to image features
   │       └─→ Attention scores captured for visualization
   └─→ Classification head → Logits [200 classes]
   ↓
5. Find max logit → Predicted class index
   ↓
6. Get class name from classes.txt
   ↓
7. Extract attention scores for predicted query
   ↓
8. Visualize attention heatmap on original image
   ↓
9. Save visualization and prediction
```

---

## 🎯 Key Concepts

### **1. Query-Class Correspondence**
- **Number of queries = Number of classes**
- Each query learns to detect features specific to one class
- Query 0 → Class 0, Query 1 → Class 1, etc.

### **2. Cross-Attention Mechanism**
- Decoder queries "look" at image features via cross-attention
- Attention weights show which image regions are important for each class
- This makes the model interpretable!

### **3. Shared Classification Head**
- All queries use the same linear layer (`presence_vector`)
- Ensures fair comparison between classes
- Attention weights directly explain the prediction

### **4. Multi-Head Attention**
- Each attention head can focus on different attributes
- For fine-grained classification: different heads might attend to:
  - Head 1: Beak shape
  - Head 2: Wing pattern
  - Head 3: Body color
  - etc.

---

## 📊 Data Flow Through Model

**Input**: Image tensor `[B, 3, H, W]`

**Step 1 - Backbone**:
```
[B, 3, 800, 800] → ResNet50 → [B, 2048, 25, 25]
+ Position Encoding → [B, 256, 25, 25]
```

**Step 2 - Input Projection**:
```
[B, 2048, 25, 25] → Conv1x1 → [B, 256, 25, 25]
```

**Step 3 - Encoder**:
```
[B, 256, 25, 25] → Flatten → [625, B, 256]
→ Self-Attention → [625, B, 256]
```

**Step 4 - Decoder**:
```
Class Queries [200, B, 256]  +  Encoded Features [625, B, 256]
→ Cross-Attention → [200, B, 256]
→ Reshape → [B, 200, 256]
```

**Step 5 - Classification**:
```
[B, 200, 256] → Linear Layer → [B, 200, 1]
→ Squeeze → [B, 200] (logits for 200 classes)
```

**Output**: Logits and attention scores for visualization

---

## 🔍 Understanding Attention Scores

**Shape**: `[dec_layers, batch_size, num_heads, num_queries, height*width]`

- **dec_layers**: Which decoder layer (usually use last layer, index 5)
- **num_heads**: Which attention head (0-7 for 8 heads)
- **num_queries**: Which class/query (0-199 for CUB dataset)
- **height*width**: Spatial positions in feature map (25×25 = 625)

**Visualization**: Reshape to `[25, 25]` → Upsample to image size → Overlay as heatmap

---

## 🚀 Running the Code

### **Training**:
```bash
python main.py --dataset_path /path/to/data --dataset_name cub --num_queries 200 --finetune detr-r50.pth
```

### **Evaluation**:
```bash
python main.py --eval --resume checkpoint.pth --dataset_path /path/to/data --dataset_name cub
```

### **Demo/Visualization**:
```bash
python run_demo.py
```

---

## 🎓 Key Differences from Standard Classification

1. **Proactive Queries**: Each class actively searches for itself (vs. passive feature extraction)
2. **Interpretability**: Attention maps show what the model looks at
3. **Fine-grained Focus**: Multi-head attention captures different attributes
4. **End-to-end**: Single transformer architecture (no separate CNN + classifier)

---

This architecture makes INTR particularly suitable for fine-grained classification where understanding *why* the model makes a prediction is as important as the prediction itself!
