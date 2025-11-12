#!/usr/bin/env python3
"""
Script to evaluate 20 randomly selected images from CUB dataset.
Prints loss, accuracy, and classification for each image individually.
"""
import os
import sys
import random
import argparse
import ssl
from pathlib import Path

# SSL workaround
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np

import datasets.transforms as T
from datasets.constants import data_mean_std
import util.misc as utils
from models import build_model

class SingleImageDataset(Dataset):
    """Dataset for a single image."""
    def __init__(self, image_path, image_label, transform=None):
        self.image_path = image_path
        self.image_label = image_label
        self.transform = transform

    def __getitem__(self, index):
        img = Image.open(self.image_path).convert('RGB')
        target = {}
        target["file_name"] = [str(self.image_path)]
        target["image_label"] = torch.tensor([self.image_label], dtype=torch.int64)
        
        if self.transform is not None:
            img, target = self.transform(img, target)
        
        return img, target

    def __len__(self):
        return 1


def get_class_name(class_idx, classes_file="demo_image/classes.txt"):
    """Get class name from class index."""
    with open(classes_file, "r") as f:
        lines = f.readlines()
    for line in lines:
        parts = line.strip().split(" ", 1)
        if parts[0] == str(class_idx):
            class_name = parts[1]
            break
    else:
        return f"Class_{class_idx}"
    
    class_name_parts = class_name.split(".")
    if len(class_name_parts) > 1:
        modified_name = " ".join(part.capitalize() for part in class_name_parts[1].split("_"))
    else:
        modified_name = class_name
    return modified_name


def get_body_part_from_position(h, w, feature_map_h, feature_map_w, image_height=800, image_width=800):
    """
    Infer approximate body part name based on spatial position in feature map.
    This is an approximation based on typical bird anatomy and image layout.
    
    Parameters:
        h, w: Spatial coordinates in feature map (typically 0-24 for 25x25)
        feature_map_h, feature_map_w: Feature map dimensions
        image_height, image_width: Original image dimensions
    
    Returns:
        Approximate body part name
    """
    # Normalize positions to [0, 1]
    norm_h = h / feature_map_h
    norm_w = w / feature_map_w
    
    # Approximate bird body part regions based on typical image layout
    # Assumes bird is roughly centered and facing left or right
    
    # Vertical regions (from top to bottom)
    if norm_h < 0.15:
        vertical_region = "upper_body"
    elif norm_h < 0.35:
        vertical_region = "head_region"
    elif norm_h < 0.65:
        vertical_region = "body_center"
    elif norm_h < 0.85:
        vertical_region = "lower_body"
    else:
        vertical_region = "tail_region"
    
    # Horizontal regions (from left to right)
    if norm_w < 0.2:
        horizontal_region = "left_side"
    elif norm_w < 0.4:
        horizontal_region = "left_center"
    elif norm_w < 0.6:
        horizontal_region = "center"
    elif norm_w < 0.8:
        horizontal_region = "right_center"
    else:
        horizontal_region = "right_side"
    
    # Map to specific body parts based on combination
    # Head/Beak region
    if vertical_region == "head_region":
        if horizontal_region in ["left_side", "left_center"]:
            return "beak/head_left"
        elif horizontal_region == "center":
            return "head/eye_center"
        else:
            return "head_right"
    
    # Upper body (shoulder/wing area)
    elif vertical_region == "upper_body":
        if horizontal_region in ["left_side", "left_center"]:
            return "left_wing/shoulder"
        elif horizontal_region == "center":
            return "upper_chest"
        else:
            return "right_wing/shoulder"
    
    # Body center (main body)
    elif vertical_region == "body_center":
        if horizontal_region in ["left_side", "left_center"]:
            return "left_side/body"
        elif horizontal_region == "center":
            return "chest/body_center"
        else:
            return "right_side/body"
    
    # Lower body (belly/legs)
    elif vertical_region == "lower_body":
        if horizontal_region in ["left_side", "left_center"]:
            return "left_leg/belly"
        elif horizontal_region == "center":
            return "belly/chest_lower"
        else:
            return "right_leg/belly"
    
    # Tail region
    else:  # tail_region
        if horizontal_region == "center":
            return "tail_center"
        else:
            return "tail_side"


def get_feature_semantic_name(channel_idx, weighted_value):
    """
    Attempt to infer semantic meaning of feature channel based on activation patterns.
    Note: Feature channels are learned and abstract, so this is an approximation.
    
    Returns a description based on activation characteristics.
    """
    abs_value = abs(weighted_value)
    
    # Very high activation (positive or negative) - likely discriminative
    if abs_value > 1.5:
        if weighted_value > 0:
            return "Strong positive feature (likely class-specific)"
        else:
            return "Strong negative feature (likely distinguishes from other classes)"
    
    # Moderate activation
    elif abs_value > 0.8:
        if weighted_value > 0:
            return "Moderate positive feature"
        else:
            return "Moderate negative feature"
    
    # Lower activation
    else:
        return "Supporting feature"


def get_all_images(dataset_path):
    """Get all images from dataset with their labels."""
    images_path = Path(dataset_path) / "CUB_200_2011" / "images"
    all_images = []
    
    class_folders = sorted([f for f in os.listdir(images_path) if os.path.isdir(images_path / f)])
    
    for class_idx, class_folder in enumerate(class_folders):
        class_path = images_path / class_folder
        image_files = list(class_path.glob("*.jpg"))
        
        for img_path in image_files:
            all_images.append((str(img_path), class_idx))
    
    return all_images


def make_transforms():
    """Create transforms for evaluation."""
    mean, std = data_mean_std.get("default", data_mean_std.get("cub", (
        torch.tensor([0.485, 0.456, 0.406]),
        torch.tensor([0.229, 0.224, 0.225]),
    )))
    
    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std)
    ])
    
    return T.Compose([
        T.RandomResize([800], max_size=1333),
        normalize,
    ])


@torch.no_grad()
def evaluate_single_image(model, criterion, image_path, image_label, device, transform):
    """Evaluate a single image and return metrics with feature analysis."""
    dataset = SingleImageDataset(image_path, image_label, transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, 
                           collate_fn=utils.collate_fn, num_workers=0)
    
    samples, targets = next(iter(dataloader))
    samples = samples.to(device)
    
    # Move targets to device
    targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v 
                for k, v in t.items()} for t in targets]
    
    # Forward pass - get all outputs including features
    outputs, encoder_output, decoder_features, attention_scores, avg_attention_scores = model(samples)
    
    # Compute loss
    loss_dict = criterion(outputs, targets, model)
    loss_value = sum(loss_dict.values()).item()
    
    # Get predictions
    query_logits = outputs['query_logits']  # [batch_size, num_classes]
    
    # Get top predictions
    probs = F.softmax(query_logits, dim=1)
    top_probs, top_indices = torch.topk(probs, k=5, dim=1)
    
    predicted_class_idx = top_indices[0, 0].item()
    predicted_prob = top_probs[0, 0].item()
    
    # Check if correct
    is_correct = (predicted_class_idx == image_label)
    
    # Top-5 accuracy
    top5_correct = (image_label in top_indices[0].cpu().numpy())
    
    # Extract important features for classification
    # 1. Decoder features for predicted class (last layer)
    # Shape: [dec_layers, batch_size, num_queries, num_features]
    # We want: last layer, predicted class query
    class_decoder_features = decoder_features[-1, 0, predicted_class_idx, :]  # [256]
    
    # 2. Attention-weighted encoder features
    # Attention scores shape: [dec_layers, batch_size, num_heads, num_queries, H*W]
    # Get attention for predicted class from last decoder layer
    last_layer_attention = attention_scores[-1, 0, :, predicted_class_idx, :]  # [num_heads, H*W]
    avg_attention = last_layer_attention.mean(dim=0)  # Average across heads [H*W]
    
    # Encoder output shape: [batch_size, num_features, H, W]
    encoder_feat = encoder_output[0]  # [256, H, W]
    H, W = encoder_feat.shape[1], encoder_feat.shape[2]
    
    # Reshape attention to spatial dimensions
    attention_map = avg_attention.view(H, W)  # [H, W]
    
    # Compute attention-weighted features
    # For each feature channel, compute weighted average across spatial locations
    attention_weights = attention_map.unsqueeze(0)  # [1, H, W]
    weighted_features = (encoder_feat * attention_weights).sum(dim=(1, 2))  # [256]
    
    # 3. Find most important feature channels
    # Use absolute values to find most activated features
    feature_importance = weighted_features.abs()
    top_feature_indices = torch.topk(feature_importance, k=min(20, len(feature_importance))).indices
    
    # 4. Find most important spatial locations
    spatial_importance = attention_map.flatten()
    top_spatial_indices = torch.topk(spatial_importance, k=min(10, len(spatial_importance))).indices
    top_spatial_coords = [(idx // W, idx % W) for idx in top_spatial_indices.cpu().numpy()]
    
    # 5. Feature statistics
    feature_stats = {
        'mean': weighted_features.mean().item(),
        'std': weighted_features.std().item(),
        'max': weighted_features.max().item(),
        'min': weighted_features.min().item(),
        'magnitude': feature_importance.sum().item(),
    }
    
    return {
        'loss': loss_value,
        'predicted_class': predicted_class_idx,
        'predicted_prob': predicted_prob,
        'true_class': image_label,
        'is_correct': is_correct,
        'top5_correct': top5_correct,
        'top5_probs': top_probs[0].cpu().numpy(),
        'top5_indices': top_indices[0].cpu().numpy(),
        # Feature analysis
        'decoder_features': class_decoder_features.cpu().numpy(),
        'weighted_features': weighted_features.cpu().numpy(),
        'top_feature_indices': top_feature_indices.cpu().numpy(),
        'top_spatial_coords': top_spatial_coords,
        'attention_map': attention_map.cpu().numpy(),
        'feature_stats': feature_stats,
        'spatial_importance': spatial_importance.cpu().numpy(),
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate random images from CUB dataset')
    parser.add_argument('--dataset_path', 
                       default='/Users/deepek/.cache/kagglehub/datasets/wenewone/cub2002011/versions/7',
                       help='Path to CUB dataset')
    parser.add_argument('--checkpoint', 
                       default='checkpoints/intr_checkpoint_cub_detr_r50.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--num_images', type=int, default=20,
                       help='Number of random images to evaluate')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', default='cpu',
                       help='Device to use (cpu/cuda)')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("=" * 80)
    print("INTR Random Image Evaluation")
    print("=" * 80)
    print(f"Dataset path: {args.dataset_path}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Number of images: {args.num_images}")
    print(f"Device: {args.device}")
    print("=" * 80)
    
    # Get all images
    print("\nLoading dataset...")
    all_images = get_all_images(args.dataset_path)
    print(f"Total images found: {len(all_images)}")
    
    # Randomly select images
    selected_images = random.sample(all_images, min(args.num_images, len(all_images)))
    print(f"Selected {len(selected_images)} images for evaluation\n")
    
    # Setup device
    device = torch.device(args.device)
    
    # Build model
    print("Loading model...")
    model_args = argparse.Namespace(
        lr_backbone=1e-5,
        batch_size=1,
        backbone='resnet50',
        dilation=False,
        position_embedding='sine',
        enc_layers=6,
        dec_layers=6,
        dim_feedforward=2048,
        hidden_dim=256,
        dropout=0.1,
        nheads=8,
        num_queries=200,
        pre_norm=False,
        dataset_name='cub',
        device=args.device,
    )
    
    model, criterion = build_model(model_args)
    model.to(device)
    model.eval()
    criterion.eval()
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    print("Model loaded successfully!\n")
    
    # Create transforms
    transform = make_transforms()
    
    # Evaluate each image
    results = []
    total_correct = 0
    total_top5_correct = 0
    total_loss = 0.0
    
    print("=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    for idx, (image_path, true_label) in enumerate(selected_images, 1):
        print(f"\n[Image {idx}/{len(selected_images)}]")
        print(f"Image: {os.path.basename(image_path)}")
        print(f"True Class: {true_label} - {get_class_name(true_label + 1)}")
        print("-" * 80)
        
        # Evaluate
        metrics = evaluate_single_image(model, criterion, image_path, true_label, device, transform)
        results.append(metrics)
        
        # Print metrics
        print(f"Loss: {metrics['loss']:.4f}")
        print(f"Predicted Class: {metrics['predicted_class']} - {get_class_name(metrics['predicted_class'] + 1)}")
        print(f"Prediction Confidence: {metrics['predicted_prob'] * 100:.2f}%")
        print(f"Correct: {'✓ YES' if metrics['is_correct'] else '✗ NO'}")
        print(f"Top-5 Correct: {'✓ YES' if metrics['top5_correct'] else '✗ NO'}")
        
        # Print top-5 predictions
        print("\nTop-5 Predictions:")
        for rank, (prob, cls_idx) in enumerate(zip(metrics['top5_probs'], metrics['top5_indices']), 1):
            marker = "✓" if cls_idx == true_label else " "
            print(f"  {rank}. {marker} Class {cls_idx} - {get_class_name(cls_idx + 1):30s} ({prob * 100:.2f}%)")
        
        # Print transformer features analysis
        print("\n" + "=" * 80)
        print("TRANSFORMER FEATURES ANALYSIS")
        print("=" * 80)
        
        # Feature statistics
        stats = metrics['feature_stats']
        print(f"\nFeature Statistics (for predicted class {metrics['predicted_class']}):")
        print(f"  Mean: {stats['mean']:.6f}")
        print(f"  Std: {stats['std']:.6f}")
        print(f"  Max: {stats['max']:.6f}")
        print(f"  Min: {stats['min']:.6f}")
        print(f"  Total Magnitude: {stats['magnitude']:.6f}")
        
        # Most important feature channels
        print(f"\nTop 20 Most Important Feature Channels (attention-weighted):")
        print(f"{'Rank':<6} {'Channel':<10} {'Value':<12} {'Magnitude':<12} {'Feature Description':<40}")
        print("-" * 80)
        for rank, feat_idx in enumerate(metrics['top_feature_indices'][:20], 1):
            feat_value = metrics['weighted_features'][feat_idx]
            feat_magnitude = abs(feat_value)
            feature_desc = get_feature_semantic_name(feat_idx, feat_value)
            print(f"  {rank:2d}.   Channel {feat_idx:3d}   {feat_value:10.4f}   {feat_magnitude:10.4f}   {feature_desc}")
        
        # Most important spatial locations
        print(f"\nTop 10 Most Important Spatial Locations (high attention):")
        print(f"{'Rank':<6} {'Position':<12} {'Attention':<12} {'Body Part (approx)':<30}")
        print("-" * 65)
        attention_flat = metrics['attention_map'].flatten()
        attn_map_h, attn_map_w = metrics['attention_map'].shape
        for rank, (h, w) in enumerate(metrics['top_spatial_coords'][:10], 1):
            attn_idx = h * attn_map_w + w
            attn_value = attention_flat[attn_idx]
            body_part = get_body_part_from_position(h, w, attn_map_h, attn_map_w)
            print(f"  {rank:2d}.   ({h:2d}, {w:2d})      {attn_value:10.6f}   {body_part}")
        
        # Decoder features summary
        decoder_feat = metrics['decoder_features']
        print(f"\nDecoder Features Summary (class-specific query features):")
        print(f"  Shape: {decoder_feat.shape}")
        print(f"  Mean: {decoder_feat.mean():.6f}")
        print(f"  Std: {decoder_feat.std():.6f}")
        print(f"  Top 10 Feature Values: {decoder_feat[np.argsort(np.abs(decoder_feat))[-10:][::-1]]}")
        
        print("=" * 80)
        
        # Update totals
        total_correct += int(metrics['is_correct'])
        total_top5_correct += int(metrics['top5_correct'])
        total_loss += metrics['loss']
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"Total Images Evaluated: {len(selected_images)}")
    print(f"Correct Predictions (Top-1): {total_correct}/{len(selected_images)} ({total_correct/len(selected_images)*100:.2f}%)")
    print(f"Correct Predictions (Top-5): {total_top5_correct}/{len(selected_images)} ({total_top5_correct/len(selected_images)*100:.2f}%)")
    print(f"Average Loss: {total_loss/len(selected_images):.4f}")
    print("=" * 80)
    
    return results


if __name__ == '__main__':
    main()

