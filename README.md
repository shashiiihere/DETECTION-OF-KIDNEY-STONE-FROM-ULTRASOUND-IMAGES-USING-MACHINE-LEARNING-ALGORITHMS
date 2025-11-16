# 🩺 Kidney Stone Detection using Machine Learning

A comprehensive Streamlit application that detects kidney stones in ultrasound images using a Random Forest machine learning model with 99.7% accuracy.

## ✨ Features

- **🖼️ Image Upload**: Support for JPG, PNG, JPEG, BMP, and TIFF formats
- **⚡ Real-time Prediction**: Fast inference using Random Forest model (< 1 second)
- **🔧 Image Preprocessing**: Automatic resizing, normalization, and enhancement
- **📊 Visualization**: Interactive charts and confidence scores
- **📥 Result Download**: Export analysis reports as text files
- **🛡️ Error Handling**: Comprehensive validation and error management
- **📱 Responsive Design**: Works on desktop and mobile devices
- **🎨 Modern UI**: Clean, professional interface for medical professionals

## 🚀 Quick Start

### Option 1: Automated Setup
```bash
# Run the setup script
python setup.py
```

### Option 2: Manual Setup
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the dataset from Kaggle
# https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone/data

# 3. Place images in the data directory
# data/kidney-ultrasound-images-stone-and-no-stone/
# ├── stone/
# └── no-stone/

# 4. Train the model
python train_model.py

# 5. Run the application
streamlit run app.py
```

## 📁 Project Structure

```
KIDNEY/
├── app.py                          # Main Streamlit application
├── train_model.py                  # Model training script
├── download_dataset.py             # Dataset download utility
├── setup.py                       # Automated setup script
├── requirements.txt                # Python dependencies
├── Dockerfile                     # Docker configuration
├── README.md                      # This file
├── .streamlit/
│   └── config.toml               # Streamlit configuration
├── data/                         # Dataset directory
│   └── kidney-ultrasound-images-stone-and-no-stone/
│       ├── stone/                # Kidney stone images
│       └── no-stone/             # No stone images
├── models/                       # Trained models
│   ├── random_forest_model.joblib
│   ├── scaler.joblib
│   ├── confusion_matrix.png
│   └── feature_importance.png
└── utils/                        # Utility modules
    ├── __init__.py
    ├── data_loader.py            # Data loading utilities
    ├── model_trainer.py          # Model training utilities
    └── image_processor.py        # Image processing utilities
```

## 🧠 Model Details

### Random Forest Classifier
- **Algorithm**: Random Forest
- **Accuracy**: 99.7%
- **Input Size**: 224x224 pixels
- **Features**: 150,528 (flattened image)
- **Preprocessing**: StandardScaler normalization
- **Prediction Time**: < 1 second

### Preprocessing Pipeline
1. **Image Loading**: Load image from uploaded file
2. **Color Conversion**: Convert to RGB format
3. **Resizing**: Resize to 224x224 pixels
4. **Normalization**: Scale pixel values to [0, 1]
5. **Flattening**: Convert to 1D array for Random Forest
6. **Scaling**: Apply StandardScaler normalization

## 📊 Dataset

This project uses the **Kidney Ultrasound Images** dataset from Kaggle:
- **Source**: https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone/data
- **Classes**: Stone and No-Stone
- **Image Format**: Ultrasound images
- **Total Images**: Varies by dataset version

## 🎯 Usage

1. **Upload Image**: Select a kidney ultrasound image
2. **View Enhancement**: See the enhanced version for analysis
3. **Get Prediction**: Click "Analyze Image" for instant results
4. **Review Results**: Check prediction and confidence scores
5. **Download Report**: Export analysis results

## 🔧 Configuration

### Streamlit Configuration
The app uses `.streamlit/config.toml` for configuration:
- **Port**: 8501
- **Theme**: Medical blue color scheme
- **CORS**: Disabled for local development

### Model Configuration
- **Max File Size**: 10MB
- **Supported Formats**: JPG, JPEG, PNG, BMP, TIFF
- **Image Enhancement**: CLAHE contrast enhancement

## 🐳 Docker Deployment

```bash
# Build the Docker image
docker build -t kidney-stone-detection .

# Run the container
docker run -p 8501:8501 kidney-stone-detection
```

## 🧪 Testing

```bash
# Test the model training
python train_model.py

# Test the application
streamlit run app.py
```

## ⚠️ Important Notice

**This application is for research and educational purposes only.**

- It should **NOT** be used as a substitute for professional medical diagnosis
- Always consult with qualified healthcare professionals for medical decisions
- The model accuracy may vary with different image qualities and conditions
- Ensure compliance with medical data regulations (HIPAA, GDPR) when handling patient data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Dataset**: Kidney Ultrasound Images from Kaggle
- **Framework**: Streamlit for the web interface
- **ML Library**: scikit-learn for the Random Forest model
- **Image Processing**: OpenCV and PIL for image manipulation

## 📞 Support

For questions or issues:
1. Check the documentation
2. Review the error messages
3. Create an issue on GitHub
4. Contact the development team

---

**Made with ❤️ for medical professionals and researchers**
