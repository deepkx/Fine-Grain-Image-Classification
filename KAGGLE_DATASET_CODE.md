# Kaggle Dataset Download Code

## Quick Code

```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download("wenewone/cub2002011")

print("Path to dataset files:", path)
```

## Installation

First, install kagglehub:
```bash
pip install kagglehub
```

## Full Script

Save this as `download_dataset.py`:

```python
#!/usr/bin/env python3
import kagglehub

def download_cub_dataset():
    """Download the CUB-200-2011 dataset from Kaggle."""
    print("Downloading CUB-200-2011 Dataset from Kaggle...")
    
    # Download latest version
    path = kagglehub.dataset_download("wenewone/cub2002011")
    
    print(f"\n✅ Dataset downloaded to: {path}")
    print(f"Full path: {path}/CUB_200_2011")
    
    return path

if __name__ == '__main__':
    download_cub_dataset()
```

## Run It

```bash
python3 download_dataset.py
```

## Dataset Structure

After download, the dataset will be at:
```
~/.cache/kagglehub/datasets/wenewone/cub2002011/versions/X/CUB_200_2011/
├── images/
│   ├── 001.Black_footed_Albatross/
│   ├── 002.Laysan_Albatross/
│   └── ...
└── ...
```

## Using the Dataset Path

After downloading, use this path in your scripts:

**For evaluate_random_images.py:**
```bash
python3 evaluate_random_images.py --dataset_path "/path/to/.cache/kagglehub/datasets/wenewone/cub2002011/versions/X"
```

**For streamlit_app.py:**
- Enter the path in the sidebar "Dataset Path" field

**For main.py:**
```bash
python3 main.py --dataset_path "/path/to/.cache/kagglehub/datasets/wenewone/cub2002011/versions/X"
```

## Alternative: Using Kaggle API

If you prefer using the Kaggle API directly:

```python
import kaggle
from pathlib import Path

# Download dataset
kaggle.api.dataset_download_files(
    'wenewone/cub2002011',
    path='./datasets',
    unzip=True
)
```

## Troubleshooting

1. **Authentication Required**: 
   - Go to https://www.kaggle.com/settings
   - Create API token
   - Place `kaggle.json` in `~/.kaggle/`

2. **Install kagglehub**:
   ```bash
   pip install kagglehub
   ```

3. **Check dataset exists**: Visit https://www.kaggle.com/datasets/wenewone/cub2002011


