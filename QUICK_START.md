# 🚀 Quick Start Guide

## Option 1: Demo Version (No Dataset Required)

**Perfect for testing the interface and functionality without downloading the dataset.**

```bash
# 1. Run the demo
python run_demo.py

# 2. The app will open at http://localhost:8501
# 3. Upload any image to test the interface
```

## Option 2: Full Production Version

**For actual kidney stone detection with the trained model.**

### Step 1: Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Or run automated setup
python setup.py
```

### Step 2: Download Dataset
1. Go to: https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone/data
2. Download the dataset
3. Extract to: `data/kidney-ultrasound-images-stone-and-no-stone/`
4. Organize images into `stone/` and `no-stone/` folders

### Step 3: Train Model
```bash
python train_model.py
```

### Step 4: Run Application
```bash
streamlit run app.py
```

## 🧪 Testing

```bash
# Test all components
python test_app.py

# Test demo version
python run_demo.py
```

## 📁 File Structure After Setup

```
KIDNEY/
├── app.py                          # Production app
├── demo_app.py                     # Demo app
├── train_model.py                  # Model training
├── run_demo.py                     # Demo runner
├── test_app.py                     # Test suite
├── requirements.txt                # Dependencies
├── README.md                       # Full documentation
├── QUICK_START.md                  # This file
├── data/                          # Dataset directory
│   └── kidney-ultrasound-images-stone-and-no-stone/
│       ├── stone/                 # Kidney stone images
│       └── no-stone/              # No stone images
├── models/                        # Trained models (after training)
│   ├── random_forest_model.joblib
│   ├── scaler.joblib
│   ├── confusion_matrix.png
│   └── feature_importance.png
└── utils/                         # Utility modules
    ├── data_loader.py
    ├── model_trainer.py
    └── image_processor.py
```

## 🎯 Usage Examples

### Demo Version
- Upload any image (doesn't need to be medical)
- See the interface and functionality
- Test all features without real predictions

### Production Version
- Upload kidney ultrasound images
- Get actual ML predictions
- Download analysis reports
- Use for research/educational purposes

## ⚠️ Important Notes

1. **Demo Version**: Uses mock model for testing interface
2. **Production Version**: Requires actual dataset and model training
3. **Medical Disclaimer**: For research/educational purposes only
4. **Data Privacy**: Images are not stored permanently

## 🆘 Troubleshooting

### Common Issues

1. **Import Errors**: Run `pip install -r requirements.txt`
2. **Model Not Found**: Run `python train_model.py` first
3. **Dataset Missing**: Download from Kaggle link above
4. **Port Already in Use**: Change port in `.streamlit/config.toml`

### Getting Help

1. Check the full README.md
2. Run the test suite: `python test_app.py`
3. Check error messages in the terminal
4. Ensure all dependencies are installed

## 🎉 Success!

Once everything is running, you'll have:
- ✅ A working kidney stone detection app
- ✅ Real-time image analysis
- ✅ Professional medical interface
- ✅ Downloadable results
- ✅ Comprehensive error handling

**Happy coding! 🩺🤖**
