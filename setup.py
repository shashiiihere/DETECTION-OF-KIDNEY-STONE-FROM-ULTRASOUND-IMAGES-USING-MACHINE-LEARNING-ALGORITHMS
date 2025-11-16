"""
Setup script for Kidney Stone Detection Application.
"""

import os
import sys
import subprocess
import platform


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error during {description}:")
        print(f"Command: {command}")
        print(f"Error: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True


def install_dependencies():
    """Install required dependencies."""
    commands = [
        ("pip install --upgrade pip", "Upgrading pip"),
        ("pip install -r requirements.txt", "Installing Python dependencies")
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            return False
    return True


def create_directories():
    """Create necessary directories."""
    directories = [
        "data",
        "models", 
        "utils",
        ".streamlit"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True


def download_sample_data():
    """Download sample data or create placeholder."""
    print("\n📥 Setting up sample data...")
    
    # Create sample dataset structure
    data_dir = "data/kidney-ultrasound-images-stone-and-no-stone"
    stone_dir = os.path.join(data_dir, "stone")
    no_stone_dir = os.path.join(data_dir, "no-stone")
    
    os.makedirs(stone_dir, exist_ok=True)
    os.makedirs(no_stone_dir, exist_ok=True)
    
    # Create README files
    with open(os.path.join(stone_dir, "README.txt"), "w") as f:
        f.write("Place kidney stone images here")
    
    with open(os.path.join(no_stone_dir, "README.txt"), "w") as f:
        f.write("Place no-stone images here")
    
    print("✅ Sample data structure created")
    print("📋 Next steps:")
    print("   1. Download the dataset from Kaggle:")
    print("      https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone/data")
    print("   2. Extract images to the appropriate directories")
    print("   3. Run: python train_model.py")
    print("   4. Run: streamlit run app.py")
    
    return True


def main():
    """Main setup function."""
    print("🩺 Kidney Stone Detection Application Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        print("❌ Failed to create directories")
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Setup sample data
    if not download_sample_data():
        print("❌ Failed to setup sample data")
        sys.exit(1)
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Quick Start Guide:")
    print("1. Download the kidney ultrasound dataset from Kaggle")
    print("2. Place images in data/kidney-ultrasound-images-stone-and-no-stone/")
    print("3. Train the model: python train_model.py")
    print("4. Run the app: streamlit run app.py")
    print("\n🌐 The app will be available at: http://localhost:8501")


if __name__ == "__main__":
    main()
