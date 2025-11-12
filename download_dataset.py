#!/usr/bin/env python3
"""
Download CUB-200-2011 dataset from Kaggle using kagglehub.
"""

import kagglehub

def download_cub_dataset():
    """
    Download the CUB-200-2011 dataset from Kaggle.
    
    Returns:
        str: Path to the downloaded dataset
    """
    print("=" * 60)
    print("Downloading CUB-200-2011 Dataset from Kaggle")
    print("=" * 60)
    
    try:
        # Download latest version
        print("\nDownloading dataset...")
        path = kagglehub.dataset_download("wenewone/cub2002011")
        
        print("\n" + "=" * 60)
        print("✅ Download Complete!")
        print("=" * 60)
        print(f"\nDataset path: {path}")
        print(f"\nFull path: {path}/CUB_200_2011")
        print("\nYou can now use this path in:")
        print("  - evaluate_random_images.py (--dataset_path)")
        print("  - streamlit_app.py (Dataset Path in sidebar)")
        print("  - main.py (--dataset_path)")
        print("=" * 60)
        
        return path
        
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Make sure kagglehub is installed: pip install kagglehub")
        print("2. You may need to authenticate with Kaggle:")
        print("   - Go to https://www.kaggle.com/settings")
        print("   - Create API token")
        print("   - Place kaggle.json in ~/.kaggle/")
        print("3. Check your internet connection")
        raise


if __name__ == '__main__':
    download_cub_dataset()
