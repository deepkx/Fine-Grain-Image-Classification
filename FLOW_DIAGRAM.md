# INTR Architecture Flow Diagram

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT: Image [B, 3, H, W]                 │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  BACKBONE (ResNet50)                                        │
│  • Extracts visual features                                 │
│  • Output: [B, 2048, H', W']                               │
│  • Adds positional encoding                                 │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  INPUT PROJECTION (Conv1x1)                                 │
│  • Reduces channels: 2048 → 256                            │
│  • Output: [B, 256, H', W']                                 │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  TRANSFORMER ENCODER                                         │
│  • Self-attention on image features                         │
│  • Enhances feature representation                         │
│  • Output: [625, B, 256]  (25×25 spatial positions)        │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  TRANSFORMER DECODER                                         │
│                                                              │
│  ┌──────────────┐         ┌──────────────┐                 │
│  │ Class Query 0│─────────┤              │                 │
│  │ Class Query 1│─────────┤  Cross-      │                 │
│  │      ...      │         │  Attention   │                 │
│  │ Class Query N│─────────┤              │                 │
│  └──────────────┘         └──────────────┘                 │
│       [200, B, 256]        [625, B, 256]                   │
│                                                              │
│  • Each query attends to all spatial positions              │
│  • Produces class-specific features                        │
│  • Captures attention scores for visualization              │
│  • Output: [B, 200, 256]                                   │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  CLASSIFICATION HEAD (Linear Layer)                          │
│  • presence_vector: [256] → [1]                             │
│  • Output: [B, 200] (logits for 200 classes)                │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  OUTPUT                                                      │
│  • query_logits: Predicted scores for each class            │
│  • attention_scores: Attention weights for visualization     │
│  • encoder_output: Feature maps                             │
└─────────────────────────────────────────────────────────────┘
```

## Data Shapes Through the Pipeline

```
Image:           [B, 3, 800, 800]
       ↓ Backbone
Features:        [B, 2048, 25, 25]
       ↓ Input Proj
Projected:       [B, 256, 25, 25]
       ↓ Flatten
Flattened:       [625, B, 256]  (25×25 = 625)
       ↓ Encoder
Encoded:         [625, B, 256]
       ↓ Decoder
Class Features:  [B, 200, 256]
       ↓ Classification
Logits:          [B, 200]
```

## Training Flow

```
START
  ↓
Load Arguments
  ↓
Build Model
  ├─→ Backbone
  ├─→ Transformer
  └─→ Classification Head
  ↓
Build Dataset
  ├─→ Load images
  └─→ Apply transforms
  ↓
Create DataLoader
  ↓
FOR each epoch:
  │
  ├─→ FOR each batch:
  │     │
  │     ├─→ Forward Pass
  │     │   ├─→ Image → Features
  │     │   ├─→ Features → Encoder
  │     │   ├─→ Queries + Features → Decoder
  │     │   └─→ Decoder output → Logits
  │     │
  │     ├─→ Compute Loss (Cross-Entropy)
  │     │
  │     ├─→ Backward Pass
  │     │
  │     └─→ Update Weights
  │
  ├─→ Evaluate on Validation Set
  │
  ├─→ Save Checkpoint
  │
  └─→ Log Metrics
  ↓
END
```

## Inference Flow (Demo)

```
START
  ↓
Load Image
  ↓
Preprocess (Resize, Normalize)
  ↓
Load Model Checkpoint
  ↓
Forward Pass
  ├─→ Get logits
  └─→ Get attention scores
  ↓
Find Predicted Class (argmax of logits)
  ↓
Extract Attention for Predicted Query
  ↓
Visualize Attention Heatmap
  ├─→ Reshape attention to [H, W]
  ├─→ Upsample to image size
  └─→ Overlay on original image
  ↓
Save Results
  ↓
END
```

## Attention Visualization Process

```
Attention Scores: [num_heads, num_queries, height*width]
                            ↓
Extract for predicted query: [num_heads, height*width]
                            ↓
For each head: [height*width] → [height, width]
                            ↓
Upsample to image size
                            ↓
Apply colormap (JET)
                            ↓
Blur for smooth visualization
                            ↓
Overlay on original image (alpha blending)
                            ↓
Display/Save
```

## Key Components Interaction

```
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│   Backbone  │─────▶│  Transformer │─────▶│ Classifier  │
│  (ResNet50) │      │ (Enc-Dec)   │      │  (Linear)   │
└─────────────┘      └─────────────┘      └─────────────┘
     │                      │                     │
     │                      │                     │
     ▼                      ▼                     ▼
  Features            Attention Scores         Logits
```

## Multi-Head Attention Concept

For a single query (class):

```
Query (Class-specific)
    │
    ├─→ Head 0 ──────▶ Attention to Region A (e.g., beak)
    ├─→ Head 1 ──────▶ Attention to Region B (e.g., wings)
    ├─→ Head 2 ──────▶ Attention to Region C (e.g., body)
    └─→ Head 7 ──────▶ Attention to Region H (e.g., tail)
    
All heads combined → Complete class-specific representation
```

Each attention head can focus on different attributes of the same class, making INTR excellent for fine-grained classification!

