"""
Script to download the kidney ultrasound dataset from Kaggle.
"""

import os
import zipfile
import requests
from pathlib import Path


def download_file_from_url(url, filename):
    """Download file from URL."""
    try:
        print(f"Downloading {filename}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"Downloaded {filename} successfully!")
        return True
    except Exception as e:
        print(f"Error downloading {filename}: {str(e)}")
        return False


def extract_zip(zip_path, extract_to):
    """Extract zip file."""
    try:
        print(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"Extracted to {extract_to}")
        return True
    except Exception as e:
        print(f"Error extracting {zip_path}: {str(e)}")
        return False


def create_sample_dataset():
    """Create a sample dataset structure for testing."""
    print("Creating sample dataset structure...")
    
    # Create directories
    data_dir = Path("data/kidney-ultrasound-images-stone-and-no-stone")
    stone_dir = data_dir / "stone"
    no_stone_dir = data_dir / "no-stone"
    
    stone_dir.mkdir(parents=True, exist_ok=True)
    no_stone_dir.mkdir(parents=True, exist_ok=True)
    
    # Create placeholder files
    (stone_dir / "README.txt").write_text("Place stone images here")
    (no_stone_dir / "README.txt").write_text("Place no-stone images here")
    
    print("Sample dataset structure created!")
    print("Please download the actual dataset from:")
    print("https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone/data")
    print("And place the images in the appropriate directories.")


def main():
    """Main function."""
    print("Kidney Ultrasound Dataset Downloader")
    print("=" * 40)
    
    # Create data directory
    os.makedirs("data", exist_ok=True)
    
    # Check if dataset already exists
    dataset_path = "data/kidney-ultrasound-images-stone-and-no-stone"
    if os.path.exists(dataset_path):
        print("Dataset directory already exists!")
        return
    
    print("Note: This script creates the directory structure.")
    print("You need to manually download the dataset from Kaggle:")
    print("https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone/data")
    print()
    
    # Create sample structure
    create_sample_dataset()
    
    print("\nNext steps:")
    print("1. Download the dataset from Kaggle")
    print("2. Extract the images to the appropriate directories")
    print("3. Run 'python train_model.py' to train the model")
    print("4. Run 'streamlit run app.py' to start the application")


if __name__ == "__main__":
    main()
