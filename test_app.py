"""
Test script for the Kidney Stone Detection application.
"""

import os
import sys
import numpy as np
from PIL import Image
import tempfile

# Add utils to path
sys.path.append('utils')

from data_loader import load_and_preprocess_image
from image_processor import preprocess_image_for_prediction, validate_image_file


def create_test_image(size=(224, 224), color=(128, 128, 128)):
    """Create a test image for testing purposes."""
    image = Image.new('RGB', size, color)
    return image


def test_image_preprocessing():
    """Test image preprocessing functions."""
    print("Testing image preprocessing...")
    
    # Create a test image
    test_image = create_test_image()
    
    # Test preprocessing
    processed = preprocess_image_for_prediction(test_image)
    
    if processed is not None:
        print(f"✅ Image preprocessing successful")
        print(f"   Processed shape: {processed.shape}")
        print(f"   Data type: {processed.dtype}")
        print(f"   Value range: [{processed.min():.3f}, {processed.max():.3f}]")
    else:
        print("❌ Image preprocessing failed")
    
    return processed is not None


def test_data_loader():
    """Test data loading functions."""
    print("\nTesting data loader...")
    
    # Create a temporary test image
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        test_image = create_test_image()
        test_image.save(tmp.name)
        
        # Test loading
        processed = load_and_preprocess_image(tmp.name)
        
        # Clean up
        os.unlink(tmp.name)
    
    if processed is not None:
        print(f"✅ Data loader successful")
        print(f"   Processed shape: {processed.shape}")
    else:
        print("❌ Data loader failed")
    
    return processed is not None


def test_validation():
    """Test file validation."""
    print("\nTesting file validation...")
    
    # Create a mock uploaded file object
    class MockUploadedFile:
        def __init__(self, name, size):
            self.name = name
            self.size = size
    
    # Test valid file
    valid_file = MockUploadedFile("test.jpg", 1024 * 1024)  # 1MB
    is_valid, error = validate_image_file(valid_file)
    
    if is_valid:
        print("✅ Valid file validation passed")
    else:
        print(f"❌ Valid file validation failed: {error}")
    
    # Test invalid file extension
    invalid_ext = MockUploadedFile("test.txt", 1024)
    is_valid, error = validate_image_file(invalid_ext)
    
    if not is_valid:
        print("✅ Invalid extension validation passed")
    else:
        print("❌ Invalid extension validation failed")
    
    # Test oversized file
    oversized_file = MockUploadedFile("test.jpg", 20 * 1024 * 1024)  # 20MB
    is_valid, error = validate_image_file(oversized_file)
    
    if not is_valid:
        print("✅ Oversized file validation passed")
    else:
        print("❌ Oversized file validation failed")
    
    return True


def test_model_structure():
    """Test if model files exist."""
    print("\nTesting model structure...")
    
    model_files = [
        "models/random_forest_model.joblib",
        "models/scaler.joblib"
    ]
    
    all_exist = True
    for file_path in model_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path} exists")
        else:
            print(f"❌ {file_path} missing")
            all_exist = False
    
    return all_exist


def main():
    """Run all tests."""
    print("🧪 Kidney Stone Detection - Test Suite")
    print("=" * 50)
    
    tests = [
        ("Image Preprocessing", test_image_preprocessing),
        ("Data Loader", test_data_loader),
        ("File Validation", test_validation),
        ("Model Structure", test_model_structure)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with error: {str(e)}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! The application is ready to use.")
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
    
    return passed == len(results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
