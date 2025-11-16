"""
Quick demo runner for the Kidney Stone Detection application.
This runs the demo version without requiring the actual dataset.
"""

import os
import sys
import subprocess
import platform


def check_dependencies():
    """Check if required dependencies are installed."""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'streamlit',
        'scikit-learn',
        'numpy',
        'pandas',
        'Pillow',
        'opencv-python',
        'matplotlib',
        'seaborn',
        'plotly'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Installing missing packages...")
        
        for package in missing_packages:
            try:
                subprocess.run([sys.executable, '-m', 'pip', 'install', package], 
                             check=True, capture_output=True)
                print(f"✅ Installed {package}")
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to install {package}: {e}")
                return False
    
    return True


def create_directories():
    """Create necessary directories."""
    print("\n📁 Creating directories...")
    
    directories = ['data', 'models', 'utils', '.streamlit']
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ {directory}/")
    
    return True


def run_demo():
    """Run the demo application."""
    print("\n🚀 Starting demo application...")
    print("=" * 50)
    print("🩺 Kidney Stone Detection - Demo Version")
    print("=" * 50)
    print("\nThis is a demonstration version using a mock model.")
    print("For production use, download the dataset and train the real model.")
    print("\nThe app will open in your default browser at: http://localhost:8501")
    print("\nPress Ctrl+C to stop the application.")
    print("=" * 50)
    
    try:
        # Run the demo app
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'demo_app.py'], check=True)
    except KeyboardInterrupt:
        print("\n\n👋 Demo application stopped by user.")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error running demo: {e}")
        return False
    
    return True


def main():
    """Main function."""
    print("🩺 Kidney Stone Detection - Demo Runner")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Failed to install dependencies. Please install manually:")
        print("pip install -r requirements.txt")
        return False
    
    # Create directories
    if not create_directories():
        print("\n❌ Failed to create directories.")
        return False
    
    # Run demo
    if not run_demo():
        print("\n❌ Failed to run demo application.")
        return False
    
    print("\n✅ Demo completed successfully!")
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
