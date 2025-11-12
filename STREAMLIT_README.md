# Streamlit Frontend for INTR Evaluation

A comprehensive Streamlit web interface for analyzing INTR model predictions on bird images with detailed feature analysis and heatmap visualizations.

## Features

- **Interactive Dashboard**: Browse through 20 (or more) randomly selected images
- **Attention Heatmaps**: Visualize where the model focuses for each prediction
- **Detailed Metrics**: View loss, accuracy, confidence scores, and feature statistics
- **Feature Analysis**: 
  - Top 20 most important feature channels with semantic descriptions
  - Top 10 spatial attention locations with approximate body part names (beak, wings, tail, etc.)
  - Decoder features summary
- **Image Gallery**: Grid view of all evaluated images with heatmaps
- **Export Data**: Download metrics as CSV

## Installation

Ensure you have Streamlit installed:
```bash
pip install streamlit pandas
```

All other dependencies should already be installed (torch, torchvision, opencv-python, matplotlib, etc.)

## Usage

Run the Streamlit app:
```bash
streamlit run streamlit_app.py
```

Or:
```bash
python3 -m streamlit run streamlit_app.py
```

The app will open in your default browser at `http://localhost:8501`

## Configuration

In the sidebar, configure:
1. **Dataset Path**: Path to your CUB dataset (default: Kaggle cache location)
2. **Checkpoint Path**: Path to the INTR model checkpoint (default: `checkpoints/intr_checkpoint_cub_detr_r50.pth`)
3. **Number of Images**: Slider to select 1-50 images (default: 20)
4. **Random Seed**: For reproducible image selection (default: 42)
5. **Use GPU**: Toggle to use GPU if available (default: False/CPU)

Click **"🚀 Run Evaluation"** to start processing.

## Interface Sections

### 1. Summary Statistics
High-level metrics showing:
- Total images evaluated
- Top-1 and Top-5 accuracy
- Average loss

### 2. Image-by-Image Analysis Tab
- Select any image from a dropdown
- View original image and attention heatmap side-by-side
- See classification results (true vs predicted class)
- View top-5 predictions with probabilities
- Detailed feature analysis:
  - Feature statistics (mean, std, max, min, magnitude)
  - Top 20 feature channels with descriptions
  - Top 10 spatial locations with body part names
  - Decoder features summary

### 3. Detailed Metrics Table Tab
- Comprehensive table of all images
- Sortable columns
- Download as CSV button

### 4. Feature Analysis Tab
- Aggregate statistics across all images
- Distribution of feature magnitudes
- Most frequently important feature channels
- Body parts focus analysis (which parts the model focuses on most)

### 5. Image Gallery
- Grid view of all images with heatmaps
- Quick status indicators (✅ correct, ❌ incorrect)
- Predicted class name and confidence

## Notes

- Results are cached in session state for faster navigation
- Model is loaded once and cached for the session
- Processing 20 images may take several minutes depending on your hardware
- The attention heatmaps show red regions where the model focuses most

## Troubleshooting

If you encounter errors:
1. Ensure the dataset path is correct
2. Check that the checkpoint file exists
3. Verify all dependencies are installed
4. Check the terminal for detailed error messages



