#!/usr/bin/env python3
"""
Streamlit frontend for INTR image evaluation and visualization.
Displays analysis of 20 random images with heatmaps and feature analysis.
"""
import streamlit as st
import os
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
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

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


# Define helper functions (same as in evaluate_random_images.py)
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


def get_all_images_helper(dataset_path):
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


def make_transforms_helper():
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


def get_body_part_from_position(h, w, feature_map_h, feature_map_w, image_height=800, image_width=800):
    """Infer approximate body part name based on spatial position."""
    norm_h = h / feature_map_h
    norm_w = w / feature_map_w
    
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
    
    if vertical_region == "head_region":
        if horizontal_region in ["left_side", "left_center"]:
            return "beak/head_left"
        elif horizontal_region == "center":
            return "head/eye_center"
        else:
            return "head_right"
    elif vertical_region == "upper_body":
        if horizontal_region in ["left_side", "left_center"]:
            return "left_wing/shoulder"
        elif horizontal_region == "center":
            return "upper_chest"
        else:
            return "right_wing/shoulder"
    elif vertical_region == "body_center":
        if horizontal_region in ["left_side", "left_center"]:
            return "left_side/body"
        elif horizontal_region == "center":
            return "chest/body_center"
        else:
            return "right_side/body"
    elif vertical_region == "lower_body":
        if horizontal_region in ["left_side", "left_center"]:
            return "left_leg/belly"
        elif horizontal_region == "center":
            return "belly/chest_lower"
        else:
            return "right_leg/belly"
    else:
        if horizontal_region == "center":
            return "tail_center"
        else:
            return "tail_side"


def get_feature_semantic_name(channel_idx, weighted_value):
    """Get semantic description of feature channel."""
    abs_value = abs(weighted_value)
    if abs_value > 1.5:
        if weighted_value > 0:
            return "Strong positive feature (likely class-specific)"
        else:
            return "Strong negative feature (likely distinguishes from other classes)"
    elif abs_value > 0.8:
        if weighted_value > 0:
            return "Moderate positive feature"
        else:
            return "Moderate negative feature"
    else:
        return "Supporting feature"


@torch.no_grad()
def evaluate_and_visualize(model, criterion, image_path, image_label, device, transform):
    """Evaluate a single image and return metrics with visualization data."""
    dataset = SingleImageDataset(image_path, image_label, transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, 
                           collate_fn=utils.collate_fn, num_workers=0)
    
    samples, targets = next(iter(dataloader))
    samples = samples.to(device)
    
    targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v 
                for k, v in t.items()} for t in targets]
    
    # Forward pass - get all outputs including features
    outputs, encoder_output, decoder_features, attention_scores, avg_attention_scores = model(samples)
    
    # Compute loss
    loss_dict = criterion(outputs, targets, model)
    loss_value = sum(loss_dict.values()).item()
    
    # Get predictions
    query_logits = outputs['query_logits']
    probs = F.softmax(query_logits, dim=1)
    top_probs, top_indices = torch.topk(probs, k=5, dim=1)
    
    predicted_class_idx = top_indices[0, 0].item()
    predicted_prob = top_probs[0, 0].item()
    is_correct = (predicted_class_idx == image_label)
    top5_correct = (image_label in top_indices[0].cpu().numpy())
    
    # Extract features
    class_decoder_features = decoder_features[-1, 0, predicted_class_idx, :]
    last_layer_attention = attention_scores[-1, 0, :, predicted_class_idx, :]
    avg_attention = last_layer_attention.mean(dim=0)
    
    encoder_feat = encoder_output[0]
    H, W = encoder_feat.shape[1], encoder_feat.shape[2]
    attention_map = avg_attention.view(H, W)
    
    attention_weights = attention_map.unsqueeze(0)
    weighted_features = (encoder_feat * attention_weights).sum(dim=(1, 2))
    
    feature_importance = weighted_features.abs()
    top_feature_indices = torch.topk(feature_importance, k=min(20, len(feature_importance))).indices
    
    spatial_importance = attention_map.flatten()
    top_spatial_indices = torch.topk(spatial_importance, k=min(10, len(spatial_importance))).indices
    top_spatial_coords = [(idx // W, idx % W) for idx in top_spatial_indices.cpu().numpy()]
    
    feature_stats = {
        'mean': weighted_features.mean().item(),
        'std': weighted_features.std().item(),
        'max': weighted_features.max().item(),
        'min': weighted_features.min().item(),
        'magnitude': feature_importance.sum().item(),
    }
    
    # Generate attention heatmap
    input_image = cv2.imread(image_path)
    if input_image is None:
        # Try with PIL if cv2 fails
        pil_img = Image.open(image_path).convert('RGB')
        input_image = np.array(pil_img)
        input_image = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    
    input_image_resized = cv2.resize(input_image, (0, 0), fx=0.8, fy=0.8)
    
    # Create heatmap for predicted class
    attention_2d = attention_map.detach().cpu().numpy()
    avg_heatmap_resized = cv2.resize(attention_2d, 
                                     (input_image_resized.shape[1], input_image_resized.shape[0]), 
                                     interpolation=cv2.INTER_CUBIC)
    
    # Normalize
    if np.max(avg_heatmap_resized) - np.min(avg_heatmap_resized) > 0:
        avg_normalized_heatmap = (avg_heatmap_resized - np.min(avg_heatmap_resized)) / \
                                 (np.max(avg_heatmap_resized) - np.min(avg_heatmap_resized))
    else:
        avg_normalized_heatmap = avg_heatmap_resized
    
    heatmap = (avg_normalized_heatmap * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.medianBlur(heatmap_colored, 15)
    heatmap_colored = cv2.GaussianBlur(heatmap_colored, (15, 15), 0)
    
    # Blend
    alpha = 0.5
    result = (input_image_resized * alpha + heatmap_colored * (1 - alpha)).astype(np.uint8)
    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    
    return {
        'loss': loss_value,
        'predicted_class': predicted_class_idx,
        'predicted_prob': predicted_prob,
        'true_class': image_label,
        'is_correct': is_correct,
        'top5_correct': top5_correct,
        'top5_probs': top_probs[0].cpu().numpy(),
        'top5_indices': top_indices[0].cpu().numpy(),
        'decoder_features': class_decoder_features.cpu().numpy(),
        'weighted_features': weighted_features.cpu().numpy(),
        'top_feature_indices': top_feature_indices.cpu().numpy(),
        'top_spatial_coords': top_spatial_coords,
        'attention_map': attention_map.cpu().numpy(),
        'feature_stats': feature_stats,
        'spatial_importance': spatial_importance.cpu().numpy(),
        'heatmap_image': result_rgb,
        'original_image': cv2.cvtColor(input_image_resized, cv2.COLOR_BGR2RGB),
        'attention_map_2d': attention_2d,
        'image_path': image_path,
    }


def load_model(device, checkpoint_path):
    """Load the INTR model."""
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
        device=device,
    )
    
    model, criterion = build_model(model_args)
    model.to(device)
    model.eval()
    criterion.eval()
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    
    return model, criterion


def main():
    st.set_page_config(
        page_title="INTR Image Classification Analysis",
        page_icon="🦅",
        layout="wide"
    )
    
    st.title("🦅 INTR: Interpretable Transformer for Bird Classification")
    st.markdown("### Comprehensive Analysis Dashboard")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        dataset_path = st.text_input(
            "Dataset Path",
            value="/Users/deepek/.cache/kagglehub/datasets/wenewone/cub2002011/versions/7",
            help="Path to CUB dataset"
        )
        checkpoint_path = st.text_input(
            "Checkpoint Path",
            value="checkpoints/intr_checkpoint_cub_detr_r50.pth",
            help="Path to model checkpoint"
        )
        num_images = st.slider("Number of Images", 1, 50, 20)
        seed = st.number_input("Random Seed", value=42, min_value=0)
        use_gpu = st.checkbox("Use GPU (if available)", value=False)
        
        if st.button("🚀 Run Evaluation", type="primary"):
            st.session_state.run_evaluation = True
            st.session_state.num_images = num_images
            st.session_state.seed = seed
    
    # Initialize session state
    if 'run_evaluation' not in st.session_state:
        st.session_state.run_evaluation = False
        st.info("👈 Configure settings in the sidebar and click 'Run Evaluation' to start")
        return
    
    # Set random seed
    random.seed(st.session_state.seed)
    np.random.seed(st.session_state.seed)
    torch.manual_seed(st.session_state.seed)
    
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    
    # Load dataset and model (cache in session state)
    cache_key = f"model_{checkpoint_path}_{device}"
    if cache_key not in st.session_state:
        with st.spinner("Loading model..."):
            try:
                model, criterion = load_model(device, checkpoint_path)
                st.session_state[cache_key] = (model, criterion)
                st.session_state['transform'] = make_transforms_helper()
            except Exception as e:
                st.error(f"Error loading model: {str(e)}")
                return
    else:
        model, criterion = st.session_state[cache_key]
    
    # Load and select images
    images_cache_key = f"images_{dataset_path}_{st.session_state.num_images}_{st.session_state.seed}"
    if images_cache_key not in st.session_state:
        with st.spinner("Loading dataset..."):
            try:
                all_images = get_all_images_helper(dataset_path)
                selected_images = random.sample(all_images, min(st.session_state.num_images, len(all_images)))
                st.session_state[images_cache_key] = selected_images
                st.success(f"✅ Selected {len(selected_images)} images")
            except Exception as e:
                st.error(f"Error loading dataset: {str(e)}")
                return
    else:
        selected_images = st.session_state[images_cache_key]
        st.success(f"✅ Using cached {len(selected_images)} images")
    
    # Evaluate all images (cache results)
    results_cache_key = f"results_{images_cache_key}"
    if results_cache_key not in st.session_state:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        all_results = []
        
        for idx, (image_path, true_label) in enumerate(selected_images):
            status_text.text(f"Processing image {idx + 1}/{len(selected_images)}...")
            progress_bar.progress((idx + 1) / len(selected_images))
            
            try:
                result = evaluate_and_visualize(model, criterion, image_path, true_label, device, st.session_state['transform'])
                result['image_path'] = image_path
                result['true_label'] = true_label
                all_results.append(result)
            except Exception as e:
                st.warning(f"Error processing image {idx + 1}: {str(e)}")
                continue
        
        progress_bar.empty()
        status_text.empty()
        st.session_state[results_cache_key] = all_results
        st.success(f"✅ Evaluated {len(all_results)} images")
    else:
        all_results = st.session_state[results_cache_key]
        st.info(f"📋 Using cached results for {len(all_results)} images")
    
    # Calculate summary statistics
    total_correct = sum(1 for r in all_results if r['is_correct'])
    total_top5_correct = sum(1 for r in all_results if r['top5_correct'])
    avg_loss = np.mean([r['loss'] for r in all_results])
    
    # Display summary
    st.header("📊 Summary Statistics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Images", len(all_results))
    with col2:
        st.metric("Top-1 Accuracy", f"{total_correct}/{len(all_results)} ({total_correct/len(all_results)*100:.1f}%)")
    with col3:
        st.metric("Top-5 Accuracy", f"{total_top5_correct}/{len(all_results)} ({total_top5_correct/len(all_results)*100:.1f}%)")
    with col4:
        st.metric("Average Loss", f"{avg_loss:.4f}")
    
    # Create tabs for different views
    tab1, tab2, tab3 = st.tabs(["🖼️ Image-by-Image Analysis", "📈 Detailed Metrics Table", "🎯 Feature Analysis"])
    
    with tab1:
        st.header("Individual Image Analysis")
        
        # Dropdown to select image
        image_names = [f"{idx + 1}. {os.path.basename(r['image_path'])}" 
                      for idx, r in enumerate(all_results)]
        selected_idx = st.selectbox("Select Image", range(len(all_results)), 
                                   format_func=lambda x: image_names[x])
        
        result = all_results[selected_idx]
        
        # Main columns for image display
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(result['original_image'], use_container_width=True)
            st.caption(f"**Image:** {os.path.basename(result['image_path'])}")
        
        with col2:
            st.subheader("Attention Heatmap")
            st.image(result['heatmap_image'], use_container_width=True)
            st.caption("Red regions = High attention | Blue regions = Low attention")
        
        # Classification results
        st.subheader("🔍 Classification Results")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("True Class", f"{result['true_class']} - {get_class_name(result['true_class'] + 1)}")
        with col2:
            status = "✅ Correct" if result['is_correct'] else "❌ Incorrect"
            st.metric("Predicted Class", 
                    f"{result['predicted_class']} - {get_class_name(result['predicted_class'] + 1)}",
                    delta=status)
        with col3:
            st.metric("Confidence", f"{result['predicted_prob'] * 100:.2f}%")
        
        st.metric("Loss", f"{result['loss']:.4f}")
        
        # Top-5 predictions
        st.subheader("Top-5 Predictions")
        top5_data = []
        for rank, (prob, cls_idx) in enumerate(zip(result['top5_probs'], result['top5_indices']), 1):
            top5_data.append({
                'Rank': rank,
                'Class Index': int(cls_idx),
                'Class Name': get_class_name(int(cls_idx) + 1),
                'Probability': f"{prob * 100:.2f}%",
                'Correct': '✓' if cls_idx == result['true_class'] else ''
            })
        st.dataframe(pd.DataFrame(top5_data), use_container_width=True, hide_index=True)
        
        # Feature Statistics
        st.subheader("📊 Feature Statistics")
        stats = result['feature_stats']
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Mean", f"{stats['mean']:.6f}")
        with col2:
            st.metric("Std", f"{stats['std']:.6f}")
        with col3:
            st.metric("Max", f"{stats['max']:.6f}")
        with col4:
            st.metric("Min", f"{stats['min']:.6f}")
        with col5:
            st.metric("Magnitude", f"{stats['magnitude']:.6f}")
        
        # Top feature channels
        st.subheader("🔢 Top 20 Most Important Feature Channels")
        feature_data = []
        attn_map_h, attn_map_w = result['attention_map'].shape
        for rank, feat_idx in enumerate(result['top_feature_indices'][:20], 1):
            feat_value = result['weighted_features'][feat_idx]
            feat_magnitude = abs(feat_value)
            feature_desc = get_feature_semantic_name(feat_idx, feat_value)
            feature_data.append({
                'Rank': rank,
                'Channel': int(feat_idx),
                'Value': f"{feat_value:.4f}",
                'Magnitude': f"{feat_magnitude:.4f}",
                'Description': feature_desc
            })
        st.dataframe(pd.DataFrame(feature_data), use_container_width=True, hide_index=True)
        
        # Spatial locations
        st.subheader("📍 Top 10 Most Important Spatial Locations")
        spatial_data = []
        attention_flat = result['attention_map'].flatten()
        for rank, (h, w) in enumerate(result['top_spatial_coords'][:10], 1):
            attn_idx = h * attn_map_w + w
            attn_value = attention_flat[attn_idx]
            body_part = get_body_part_from_position(h, w, attn_map_h, attn_map_w)
            spatial_data.append({
                'Rank': rank,
                'Position (H, W)': f"({h}, {w})",
                'Attention': f"{attn_value:.6f}",
                'Body Part (approx)': body_part
            })
        st.dataframe(pd.DataFrame(spatial_data), use_container_width=True, hide_index=True)
        
        # Decoder features
        st.subheader("🧠 Decoder Features Summary")
        decoder_feat = result['decoder_features']
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Shape:** {decoder_feat.shape}")
            st.write(f"**Mean:** {decoder_feat.mean():.6f}")
            st.write(f"**Std:** {decoder_feat.std():.6f}")
        with col2:
            top_10_values = decoder_feat[np.argsort(np.abs(decoder_feat))[-10:][::-1]]
            st.write("**Top 10 Feature Values:**")
            st.write(", ".join([f"{v:.4f}" for v in top_10_values]))
    
    with tab2:
        st.header("📊 All Images Metrics")
        
        # Create comprehensive dataframe
        metrics_data = []
        for idx, result in enumerate(all_results):
            metrics_data.append({
                'Image': os.path.basename(result['image_path']),
                'True Class': f"{result['true_class']} - {get_class_name(result['true_class'] + 1)}",
                'Predicted Class': f"{result['predicted_class']} - {get_class_name(result['predicted_class'] + 1)}",
                'Correct': '✓' if result['is_correct'] else '✗',
                'Confidence': f"{result['predicted_prob'] * 100:.2f}%",
                'Loss': f"{result['loss']:.4f}",
                'Top-5 Correct': '✓' if result['top5_correct'] else '✗',
                'Feature Magnitude': f"{result['feature_stats']['magnitude']:.2f}",
                'Feature Mean': f"{result['feature_stats']['mean']:.4f}",
                'Feature Std': f"{result['feature_stats']['std']:.4f}",
            })
        
        df = pd.DataFrame(metrics_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Metrics as CSV",
            data=csv,
            file_name="intr_evaluation_metrics.csv",
            mime="text/csv"
        )
    
    with tab3:
        st.header("🎯 Feature Analysis Across Images")
        
        # Aggregate feature statistics
        all_magnitudes = [r['feature_stats']['magnitude'] for r in all_results]
        all_means = [r['feature_stats']['mean'] for r in all_results]
        all_stds = [r['feature_stats']['std'] for r in all_results]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Feature Magnitude Distribution")
            fig, ax = plt.subplots()
            ax.hist(all_magnitudes, bins=20, edgecolor='black')
            ax.set_xlabel("Feature Magnitude")
            ax.set_ylabel("Number of Images")
            ax.set_title("Distribution of Feature Activation Magnitude")
            st.pyplot(fig)
        
        with col2:
            st.subheader("Feature Statistics")
            stats_df = pd.DataFrame({
                'Metric': ['Mean', 'Std', 'Max', 'Min'],
                'Magnitude': [
                    np.mean(all_magnitudes),
                    np.std(all_magnitudes),
                    np.max(all_magnitudes),
                    np.min(all_magnitudes)
                ],
                'Feature Mean': [
                    np.mean(all_means),
                    np.std(all_means),
                    np.max(all_means),
                    np.min(all_means)
                ],
                'Feature Std': [
                    np.mean(all_stds),
                    np.std(all_stds),
                    np.max(all_stds),
                    np.min(all_stds)
                ]
            })
            st.dataframe(stats_df, use_container_width=True, hide_index=True)
        
        # Most common important channels across images
        st.subheader("Most Frequently Important Feature Channels")
        all_top_channels = []
        for result in all_results:
            all_top_channels.extend(result['top_feature_indices'][:10].tolist())
        
        from collections import Counter
        channel_counts = Counter(all_top_channels)
        common_channels = pd.DataFrame([
            {'Channel': ch, 'Frequency': count, 'Percentage': f"{count/len(all_results)*100:.1f}%"}
            for ch, count in channel_counts.most_common(20)
        ])
        st.dataframe(common_channels, use_container_width=True, hide_index=True)
        
        # Body parts analysis
        st.subheader("Body Parts Focus Analysis")
        all_body_parts = []
        for result in all_results:
            attn_map_h, attn_map_w = result['attention_map'].shape
            for h, w in result['top_spatial_coords'][:5]:  # Top 5 for each image
                body_part = get_body_part_from_position(h, w, attn_map_h, attn_map_w)
                all_body_parts.append(body_part)
        
        body_part_counts = Counter(all_body_parts)
        body_parts_df = pd.DataFrame([
            {'Body Part': part, 'Frequency': count, 'Percentage': f"{count/len(all_body_parts)*100:.1f}%"}
            for part, count in body_part_counts.most_common(15)
        ])
        st.dataframe(body_parts_df, use_container_width=True, hide_index=True)
    
    # Gallery view - show all images with thumbnails
    st.header("🖼️ Image Gallery")
    
    # Create grid of images
    num_cols = 5
    num_rows = (len(all_results) + num_cols - 1) // num_cols
    
    for row in range(num_rows):
        cols = st.columns(num_cols)
        for col_idx in range(num_cols):
            img_idx = row * num_cols + col_idx
            if img_idx < len(all_results):
                with cols[col_idx]:
                    result = all_results[img_idx]
                    st.image(result['heatmap_image'], use_container_width=True)
                    status = "✅" if result['is_correct'] else "❌"
                    st.caption(f"{status} {os.path.basename(result['image_path'])[:30]}...")
                    st.caption(f"Pred: {get_class_name(result['predicted_class'] + 1)[:20]}")
                    st.caption(f"Conf: {result['predicted_prob'] * 100:.1f}%")


if __name__ == '__main__':
    main()

