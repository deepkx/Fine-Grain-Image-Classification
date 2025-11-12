# Computer Vision Operations in INTR

This document provides a comprehensive explanation of all computer vision operations performed in the INTR codebase, along with the reasoning behind each operation.

---

## Table of Contents

1. [Image Loading and Conversion](#1-image-loading-and-conversion)
2. [Image Preprocessing and Transforms](#2-image-preprocessing-and-transforms)
3. [Feature Extraction (Backbone)](#3-feature-extraction-backbone)
4. [Position Encoding](#4-position-encoding)
5. [Spatial Operations](#5-spatial-operations)
6. [Attention Visualization Operations](#6-attention-visualization-operations)

---

## 1. Image Loading and Conversion

### 1.1 PIL Image Loading (`PIL.Image.open()`)

**Operation**: Load image from file system and convert to RGB format  
**Location**: `datasets/build.py`, `run_demo.py`, `evaluate_random_images.py`

```python
img = Image.open(image_path).convert('RGB')
```

**Why**:
- **Standardization**: Ensures all images are in RGB color space regardless of input format (grayscale, RGBA, etc.)
- **Consistency**: RGB is the standard format expected by PyTorch models (3 channels)
- **Model Compatibility**: ResNet and transformer architectures expect 3-channel RGB input

---

### 1.2 OpenCV Image Loading (`cv2.imread()`)

**Operation**: Load image using OpenCV for visualization  
**Location**: `run_demo.py`, `tools/visualization.py`

```python
input_image = cv2.imread(image_path)
```

**Why**:
- **BGR Format**: OpenCV loads images in BGR format (Blue-Green-Red) instead of RGB
- **Visualization**: Used specifically for visualization where we need pixel-level manipulation
- **Note**: Must convert BGR→RGB before displaying with matplotlib

---

## 2. Image Preprocessing and Transforms

### 2.1 Image Resizing (`RandomResize` / `F.resize()`)

**Operation**: Resize images to a target size while maintaining aspect ratio  
**Location**: `datasets/transforms.py:85-141`

**Training**:
```python
scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
T.RandomResize(scales, max_size=1333)
```

**Validation/Testing**:
```python
T.RandomResize([800], max_size=1333)
```

**Why**:
- **Multi-scale Training**: Random scales improve model robustness to different image sizes (data augmentation)
- **Fixed Size Inference**: Consistent input size for validation/testing ensures fair comparison
- **Memory Management**: Limits maximum dimension to 1333px to prevent GPU memory issues
- **Aspect Ratio Preservation**: Maintains image proportions to avoid distortion
- **Transformer Input**: Transformers work better with fixed-size inputs or consistent aspect ratios

---

### 2.2 Image Normalization (`Normalize`)

**Operation**: Normalize pixel values using ImageNet statistics  
**Location**: `datasets/transforms.py:251-267`

```python
mean = [0.485, 0.456, 0.406]  # RGB mean
std = [0.229, 0.224, 0.225]    # RGB std
F.normalize(image, mean=mean, std=std)
```

**Why**:
- **Pre-trained Models**: ResNet50 was pre-trained on ImageNet with these statistics
- **Input Distribution**: Normalizes pixel values (0-255) to approximately (-2, 2) range
- **Training Stability**: Helps gradient flow and prevents activation saturation
- **Convergence Speed**: Standardized inputs lead to faster and more stable training
- **Zero-Centering**: Subtracting mean centers the data, making optimization easier

**Mathematical Formula**:
```
normalized_pixel = (pixel - mean) / std
```

---

### 2.3 Tensor Conversion (`ToTensor`)

**Operation**: Convert PIL Image to PyTorch tensor  
**Location**: `datasets/transforms.py:237-239`

```python
F.to_tensor(img)  # Converts PIL Image[H, W, C] to Tensor[C, H, W]
```

**Why**:
- **PyTorch Format**: PyTorch expects tensors in CHW format (Channels, Height, Width)
- **Automatic Scaling**: Converts pixel values from [0, 255] to [0.0, 1.0]
- **Batch Processing**: Tensor format is required for batching operations
- **GPU Transfer**: Tensors can be easily moved to GPU for computation

---

### 2.4 Random Horizontal Flip (`RandomHorizontalFlip`)

**Operation**: Randomly flip images horizontally with 50% probability  
**Location**: `datasets/transforms.py:190-197`

```python
if random.random() < 0.5:
    return hflip(img, target)
```

**Why**:
- **Data Augmentation**: Doubles the effective training dataset
- **Invariance**: Birds/animals look the same when flipped (no inherent left-right bias)
- **Generalization**: Prevents model from overfitting to specific orientations
- **Training Only**: Applied during training, not during validation/testing

---

### 2.5 Random Cropping (`RandomSizeCrop`)

**Operation**: Randomly crop a region from the image  
**Location**: `datasets/transforms.py:166-175`

```python
w = random.randint(min_size, min(img.width, max_size))
h = random.randint(min_size, min(img.height, max_size))
```

**Why**:
- **Data Augmentation**: Creates new training samples by focusing on different regions
- **Object Localization**: Forces model to learn from partial views
- **Fine-grained Focus**: For fine-grained classification, helps model learn distinguishing features
- **Scale Invariance**: Teaches model to recognize objects at different scales

**Note**: Not used in INTR's default configuration, but available for training

---

## 3. Feature Extraction (Backbone)

### 3.1 ResNet50 Backbone

**Operation**: Extract visual features using pre-trained ResNet50  
**Location**: `models/backbone.py:84-94`

```python
backbone = torchvision.models.resnet50(pretrained=True)
```

**Why**:
- **Transfer Learning**: Leverages features learned on ImageNet (1.2M images, 1000 classes)
- **Rich Representations**: Deep layers capture high-level semantic features
- **Proven Architecture**: ResNet is a proven architecture for visual recognition
- **Feature Map Output**: Returns feature maps (not flattened features), preserving spatial information
- **Efficiency**: Pre-trained weights significantly reduce training time and data requirements

**Output Shape**: `[batch_size, 2048, H', W']` where H' and W' are downsampled spatial dimensions

---

### 3.2 Frozen Batch Normalization (`FrozenBatchNorm2d`)

**Operation**: Use fixed BatchNorm statistics instead of learning them  
**Location**: `models/backbone.py:21-57`

```python
class FrozenBatchNorm2d(torch.nn.Module):
    # Uses pre-computed running_mean and running_var
```

**Why**:
- **Stability**: Prevents distribution shift during fine-tuning
- **Pre-trained Compatibility**: Preserves statistics from ImageNet pre-training
- **Training Speed**: Faster training since BatchNorm stats don't need to be updated
- **Small Batch Size**: Important when using small batches (BatchNorm can be unstable)
- **Consistent Features**: Ensures feature extraction remains consistent across batches

**Mathematical Formula**:
```
output = (input - running_mean) / sqrt(running_var + eps) * weight + bias
```

---

### 3.3 Mask Interpolation (`F.interpolate()`)

**Operation**: Resize masks to match feature map dimensions  
**Location**: `models/backbone.py:80`

```python
mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
```

**Why**:
- **Spatial Alignment**: Feature maps are downsampled, so masks must match
- **Padding Handling**: Mask tracks which pixels are padding vs actual image content
- **Transformer Input**: Transformer needs to know which positions to ignore
- **Nearest Neighbor**: Uses nearest neighbor interpolation to preserve binary mask nature

**Example**: If input image is 800×800 and feature map is 25×25, mask is downsampled accordingly

---

## 4. Position Encoding

### 4.1 Sine Position Embedding (`PositionEmbeddingSine`)

**Operation**: Generate 2D positional encodings using sinusoidal functions  
**Location**: `models/position_encoding.py:15-51`

```python
# X and Y positional embeddings using sine/cosine
pos_x = sin/cos(x_embed / temperature^(2i/d_model))
pos_y = sin/cos(y_embed / temperature^(2i/d_model))
```

**Why**:
- **Spatial Awareness**: Transformers are permutation-invariant; position encoding adds spatial information
- **Multi-scale Frequencies**: Different frequencies capture different spatial scales
- **Image Adaptation**: Generalizes 1D position encoding from NLP to 2D images
- **No Learning**: Deterministic, doesn't require training
- **Absolute Position**: Encodes absolute pixel positions

**Key Parameters**:
- **temperature**: 10000 - controls frequency spacing
- **normalize**: True - scales positions to [0, 2π] range
- **num_pos_feats**: 128 (hidden_dim/2) - half for X, half for Y

**Mathematical Formula**:
```
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

---

### 4.2 Learned Position Embedding (`PositionEmbeddingLearned`)

**Operation**: Learn positional encodings during training  
**Location**: `models/position_encoding.py:54-79`

**Why**:
- **Adaptability**: Can learn optimal position representations for the task
- **Alternative to Sine**: Some tasks may benefit from learned positions
- **Limited Resolution**: Currently supports up to 50×50 positions

**Note**: INTR uses sine position encoding by default

---

## 5. Spatial Operations

### 5.1 Flattening (`flatten()`)

**Operation**: Convert 2D feature maps to 1D sequences  
**Location**: `models/transformer.py:54`

```python
src = src.flatten(2).permute(2, 0, 1)  # [B, C, H, W] → [H*W, B, C]
```

**Why**:
- **Sequence Format**: Transformers expect sequences, not 2D grids
- **Attention Mechanism**: Self-attention works on sequences of tokens
- **Spatial Tokens**: Each spatial position becomes a "token" for the transformer
- **Preserve Features**: Channels are preserved, only spatial dimensions are flattened

**Example**: Feature map `[1, 256, 25, 25]` → `[625, 1, 256]` (625 spatial positions, each with 256 features)

---

### 5.2 Reshaping (`reshape()`)

**Operation**: Reshape tensors for different operations  
**Location**: Multiple locations

**Examples**:

1. **Attention Score Reshaping** (`run_demo.py:175`):
```python
heatmap_head = attention_score.reshape(encoder_output.shape[2], encoder_output.shape[3])
```
**Why**: Convert flattened attention scores back to 2D spatial grid for visualization

2. **BatchNorm Reshaping** (`models/backbone.py:50-53`):
```python
w = self.weight.reshape(1, -1, 1, 1)  # [C] → [1, C, 1, 1]
```
**Why**: Broadcast BatchNorm parameters across spatial dimensions (H, W)

---

### 5.3 Permutation (`permute()`)

**Operation**: Reorder tensor dimensions  
**Location**: `models/transformer.py:54-55`

```python
src = src.flatten(2).permute(2, 0, 1)  # [B, C, H*W] → [H*W, B, C]
```

**Why**:
- **Transformer Format**: Transformers expect `[sequence_length, batch_size, features]`
- **Sequence First**: Sequence dimension must be first for efficient attention computation
- **Batch Processing**: Batch dimension in middle allows parallel processing

---

### 5.4 Input Projection (Conv1x1)

**Operation**: Project backbone features to transformer dimension  
**Location**: `models/intr.py:42`

```python
self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
# [B, 2048, H, W] → [B, 256, H, W]
```

**Why**:
- **Dimension Matching**: ResNet outputs 2048 channels, transformer expects 256 (hidden_dim)
- **Channel Reduction**: Reduces computational cost in transformer
- **Learnable Mapping**: Learns optimal feature space for transformer
- **Spatial Preservation**: 1×1 convolution preserves spatial dimensions

---

## 6. Attention Visualization Operations

### 6.1 Attention Score Extraction

**Operation**: Extract attention weights from decoder layers  
**Location**: `run_demo.py:157-158`

```python
attention_score = attention_scores[5, :, :, :, :]  # Last decoder layer
attention_score_pred_query = attention_score[:, :, query_index, :]
```

**Why**:
- **Last Layer**: Final decoder layer contains most refined attention patterns
- **Class-Specific**: Each query corresponds to a class, extract the predicted class's attention
- **Multi-Head**: Contains attention from all heads (8 heads default)

**Shape**: `[batch, num_heads, num_queries, spatial_positions]`

---

### 6.2 Attention Heatmap Resizing (`cv2.resize()`)

**Operation**: Resize attention map from feature space to image space  
**Location**: `run_demo.py:146`

```python
avg_heatmap_resized = cv2.resize(
    attention, 
    (input_image.shape[1], input_image.shape[0]), 
    interpolation=cv2.INTER_CUBIC
)
```

**Why**:
- **Spatial Mismatch**: Attention maps are at feature resolution (e.g., 25×25), images are original size (e.g., 800×800)
- **Visualization**: Need to overlay on original image, so sizes must match
- **Cubic Interpolation**: Smooth upsampling produces visually pleasing heatmaps
- **Proportional Scaling**: Maintains relative attention patterns

---

### 6.3 Heatmap Normalization

**Operation**: Normalize attention values to [0, 1] range  
**Location**: `run_demo.py:147`

```python
avg_normalized_heatmap = (avg_heatmap_resized - np.min(avg_heatmap_resized)) / \
                         (np.max(avg_heatmap_resized) - np.min(avg_heatmap_resized))
```

**Why**:
- **Color Mapping**: Colormaps (like JET) expect values in [0, 1] range
- **Contrast**: Enhances visual contrast by using full range
- **Min-Max Scaling**: Preserves relative attention strengths while normalizing scale
- **Visualization Quality**: Makes attention patterns more visible

---

### 6.4 Colormap Application (`cv2.applyColorMap()`)

**Operation**: Convert grayscale heatmap to colored visualization  
**Location**: `run_demo.py:149`

```python
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
```

**Why**:
- **Visual Interpretation**: Color makes attention patterns easier to interpret
- **JET Colormap**: Blue (low attention) → Green → Yellow → Red (high attention)
- **Intuitive**: Humans interpret color gradients better than grayscale
- **Standard Practice**: JET colormap is standard for attention visualization

---

### 6.5 Blurring Operations

**Operation**: Apply smoothing filters to attention heatmap  
**Location**: `run_demo.py:150-151`

```python
heatmap = cv2.medianBlur(heatmap, 15)
heatmap = cv2.GaussianBlur(heatmap, (15, 15), 0)
```

**Why**:
- **Smooth Visualization**: Removes pixel-level noise for cleaner visualization
- **Median Blur**: Removes salt-and-pepper noise while preserving edges
- **Gaussian Blur**: Creates smooth gradients for aesthetically pleasing heatmaps
- **Feature Resolution**: Attention maps are downsampled, blurring helps interpolate smoothly
- **Human Perception**: Smooth gradients are easier to interpret than sharp boundaries

---

### 6.6 Alpha Blending (`SuperImposeHeatmap`)

**Operation**: Overlay colored heatmap on original image  
**Location**: `run_demo.py:152`

```python
result = (input_image * alpha + heatmap * (1 - alpha)).astype(np.uint8)
```

**Why**:
- **Context Preservation**: Original image provides context for where attention is focused
- **Transparency**: Alpha blending (default 0.5) balances heatmap visibility with image clarity
- **Interpretability**: See both "what" the model is looking at (heatmap) and "where" it is (image)
- **Visual Appeal**: Creates interpretable visualizations showing model reasoning

**Alpha Parameter**:
- `alpha = 0.5`: 50% original image, 50% heatmap (balanced)
- Lower alpha → more heatmap visible
- Higher alpha → more original image visible

---

## 7. Additional Operations

### 7.1 Image Resizing for Display

**Operation**: Resize image to 80% for visualization  
**Location**: `run_demo.py:162`

```python
input_image = cv2.resize(input_image, (0, 0), fx=0.8, fy=0.8)
```

**Why**:
- **Display Size**: Reduces image size for better visualization layout
- **Memory**: Smaller images use less memory for plotting
- **Aspect Ratio**: Maintains aspect ratio with scale factors (fx, fy)
- **Readability**: Smaller images fit better in subplot grids

---

### 7.2 Channel Conversion (BGR → RGB)

**Operation**: Convert OpenCV BGR images to RGB for matplotlib  
**Location**: `run_demo.py:171, 187`

```python
cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
```

**Why**:
- **Color Correction**: OpenCV uses BGR, matplotlib expects RGB
- **Correct Colors**: Without conversion, images appear with swapped red/blue channels
- **Display Accuracy**: Ensures visualization shows correct colors

---

## 8. Summary Table

| Operation | Location | Purpose | Key Reason |
|-----------|----------|---------|------------|
| RGB Conversion | Image loading | Standardize input format | Model compatibility |
| Resize (Random) | Training | Data augmentation | Improve generalization |
| Resize (Fixed) | Inference | Consistent input size | Fair evaluation |
| Normalization | All | Standardize pixel values | Pre-trained model compatibility |
| ToTensor | All | Convert to PyTorch format | Batch processing |
| Horizontal Flip | Training | Data augmentation | Increase dataset diversity |
| ResNet50 | Backbone | Feature extraction | Transfer learning |
| Frozen BatchNorm | Backbone | Stable features | Preserve pre-trained stats |
| Position Encoding | Transformer | Spatial awareness | Add location information |
| Flatten | Transformer | Sequence format | Attention computation |
| Input Projection | Transformer | Dimension reduction | Computational efficiency |
| Attention Extraction | Visualization | Interpretability | Understand model focus |
| Heatmap Resize | Visualization | Size matching | Overlay on image |
| Normalization | Visualization | Color mapping | Full range utilization |
| Colormap | Visualization | Color encoding | Human interpretation |
| Blurring | Visualization | Smoothing | Aesthetic appeal |
| Alpha Blending | Visualization | Context preservation | Interpretable visualization |

---

## 9. Design Principles

### 9.1 Why These Operations?

1. **Standardization**: All operations ensure consistent input format across the pipeline
2. **Efficiency**: Operations are optimized for GPU computation and memory usage
3. **Interpretability**: Visualization operations make model decisions understandable
4. **Robustness**: Augmentation operations improve model generalization
5. **Compatibility**: Operations maintain compatibility with pre-trained models

### 9.2 Operation Pipeline Flow

```
Raw Image
  ↓ [PIL Load + RGB Convert]
RGB Image [H, W, 3]
  ↓ [ToTensor]
Tensor [3, H, W] (0-255 → 0-1)
  ↓ [Resize]
Tensor [3, H', W'] (resized)
  ↓ [Normalize]
Normalized Tensor [3, H', W'] (mean=0, std=1)
  ↓ [ResNet50 Backbone]
Feature Map [2048, H'', W'']
  ↓ [Input Projection]
Feature Map [256, H'', W'']
  ↓ [Position Encoding]
Feature Map + Position [256, H'', W'']
  ↓ [Flatten + Permute]
Sequence [H''*W'', B, 256]
  ↓ [Transformer]
Class Features [num_classes, B, 256]
  ↓ [Classification]
Logits [B, num_classes]
```

---

This document covers all major computer vision operations in INTR. Each operation has been carefully chosen to optimize performance, interpretability, and compatibility with the transformer architecture.

