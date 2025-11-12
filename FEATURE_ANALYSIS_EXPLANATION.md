# Transformer Feature Analysis Explanation

This document explains what the transformer features printed during evaluation represent and why they are important for understanding the model's classification decisions.

---

## Overview

When evaluating images, INTR now prints detailed information about the transformer features that contribute most to the classification. This helps understand **what features** and **where in the image** the model considers most important for its prediction.

---

## Types of Features Analyzed

### 1. **Attention-Weighted Encoder Features**

**What it is**: These are the transformer encoder features weighted by how much attention the predicted class query pays to each spatial location.

**Shape**: `[256]` - One value per feature channel

**Calculation**:
```
For each feature channel c:
  weighted_feature[c] = Σ (encoder_feature[c, h, w] × attention[h, w])
                       over all spatial positions (h, w)
```

**Why it matters**:
- Shows which **feature dimensions** (channels) are most activated for the predicted class
- Channels with high magnitude contribute more to the classification
- Positive values indicate features that support the prediction
- Negative values may indicate features that distinguish this class from others

**Example Interpretation**:
- Channel 47 with value -2.36: This feature channel is strongly activated (negatively) for this class
- Channel 114 with value 1.76: This feature channel is strongly activated (positively) for this class

---

### 2. **Decoder Features (Class-Specific Query Features)**

**What it is**: The final output from the transformer decoder for the predicted class query. This represents what the class query "learned" after attending to the image.

**Shape**: `[256]` - One value per feature dimension

**Why it matters**:
- These are the **learned class-specific representations**
- Each class query learns to extract class-specific information
- High absolute values indicate strong activation in those feature dimensions
- These features directly feed into the classification head

**What the values mean**:
- Large positive values: Strong support for this class
- Large negative values: Strong rejection of other classes (or distinguishing features)
- Values near zero: Less important for this classification

---

### 3. **Spatial Attention Locations**

**What it is**: The spatial positions (height, width) in the feature map where the class query pays the most attention.

**Shape**: Attention map `[H, W]` (typically 25×25 for 800px input)

**Why it matters**:
- Shows **where in the image** the model focuses for classification
- High attention positions correspond to discriminative regions
- Useful for understanding what parts of the bird/object the model uses for classification

**Example Interpretation**:
- Position (9, 1) with attention 0.0055: The model pays relatively high attention to this spatial location
- Multiple high-attention positions: The model uses multiple regions for classification (common in fine-grained tasks)

---

### 4. **Feature Statistics**

**What it is**: Summary statistics of the attention-weighted features:
- **Mean**: Average feature activation
- **Std**: Variability across features
- **Max/Min**: Extreme values
- **Total Magnitude**: Sum of absolute values (overall feature activation strength)

**Why it matters**:
- **Mean near zero**: Balanced positive/negative features
- **High Std**: Some features much more important than others
- **High Magnitude**: Strong overall feature activation (confident prediction)
- **Low Magnitude**: Weak feature activation (uncertain prediction)

---

## Understanding the Output

### Example Output Breakdown:

```
Feature Statistics (for predicted class 32):
  Mean: -0.007918      ← Slightly negative average (balanced)
  Std: 0.389695        ← Moderate variability
  Max: 1.538766        ← Strongest positive feature
  Min: -2.054165       ← Strongest negative feature
  Total Magnitude: 66.23  ← Strong overall activation (confident)
```

**Interpretation**: The model is confident (high magnitude) with moderate feature diversity. Strong negative features may help distinguish this class from similar ones.

---

```
Top 20 Most Important Feature Channels:
  1. Channel  47: value= -2.0542, magnitude=2.0542
  2. Channel  93: value= -2.0514, magnitude=2.0514
  3. Channel 114: value=  1.5388, magnitude=1.5388
  ...
```

**Interpretation**:
- Channels 47 and 93: Most important (strong negative activation)
- Channel 114: Strong positive activation
- These channels carry the most discriminative information for this class

---

```
Top 10 Most Important Spatial Locations:
  1. Position ( 9,  1): attention=0.005457
  2. Position (30, 16): attention=0.004288
  ...
```

**Interpretation**:
- The model focuses on multiple regions (typical for fine-grained classification)
- Higher attention values indicate more important regions
- These correspond to specific parts of the bird (e.g., beak, wings, body)

---

## Why This Analysis Matters

### 1. **Interpretability**
- Understand what the model "sees" and uses for classification
- Identify which feature channels encode class-specific information

### 2. **Debugging**
- Low magnitude → uncertain predictions
- Concentration on few channels → may indicate overfitting
- Spatial locations → verify model focuses on relevant regions

### 3. **Feature Understanding**
- See which learned features are most discriminative
- Understand how the transformer combines spatial and channel information
- Identify patterns across different images

### 4. **Model Validation**
- Verify attention focuses on relevant image regions
- Check if feature activations are reasonable
- Compare feature importance across classes

---

## Technical Details

### Feature Channel Numbers
- **256 channels total** (hidden_dim)
- Each channel represents a learned feature dimension
- Channels are learned during training (not interpretable by themselves)
- What matters is which channels are activated for which classes

### Spatial Coordinates
- **Coordinate system**: (height, width) in feature map space
- **Feature map size**: Typically 25×25 for 800px input images
- **Downsampling**: ResNet50 downsamples by factor of ~32
- **Attention normalization**: Values sum to 1 across all spatial positions (softmax)

### Attention Weighting
- Attention weights are normalized (softmax) → sum to 1.0
- Higher attention = more focus on that spatial location
- Attention-weighted features emphasize important regions

---

## Using This Information

1. **For Research**: Understand what features INTR learns for fine-grained classification
2. **For Debugging**: Identify when and why predictions fail
3. **For Visualization**: Combine with attention heatmaps to see both "where" and "what" features
4. **For Comparison**: Compare features across different classes to understand distinctions

---

## Example Use Case

**Scenario**: Model predicts "Painted Bunting" correctly

**What the features tell us**:
- **High attention** at positions (15, 12), (16, 13) → Model focuses on bird's head/beak region
- **Strong activation** in channels 47, 114, 93 → These encode bunting-specific features
- **High magnitude** (75.5) → Model is very confident
- **Decoder features** show strong positive activations → Query successfully found class-specific features

**Insight**: The model uses head/beak features (common for bird classification) with high confidence.

---

This feature analysis complements the attention visualization by providing quantitative insights into the transformer's internal representations and decision-making process.

