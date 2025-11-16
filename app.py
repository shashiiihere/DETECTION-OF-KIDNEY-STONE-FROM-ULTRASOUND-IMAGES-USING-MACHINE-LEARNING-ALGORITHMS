"""
Kidney Stone Detection App using Streamlit and Random Forest ML Model.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import os
import base64
from datetime import datetime
import io

# Import our utilities
from utils.data_loader import load_model
from utils.image_processor import (
    preprocess_image_for_prediction, 
    resize_image_for_display, 
    image_to_base64,
    validate_image_file,
    enhance_image_contrast
)

# Page configuration
st.set_page_config(
    page_title="Kidney Stone Detection",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    .upload-section {
        border: 2px dashed #1f77b4;
        border-radius: 0.5rem;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_ml_model():
    """Load the trained ML model and scaler."""
    try:
        model_path = "models/random_forest_model.joblib"
        scaler_path = "models/scaler.joblib"
        
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            st.error("Model files not found! Please run the training script first.")
            return None, None
        
        model, scaler = load_model(model_path, scaler_path)
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

def predict_kidney_stone(model, scaler, image):
    """Make prediction on the uploaded image."""
    try:
        # Preprocess the image
        processed_image = preprocess_image_for_prediction(image)
        
        if processed_image is None:
            return None, None
        
        # Scale the features
        processed_image_scaled = scaler.transform([processed_image])
        
        # Make prediction
        prediction = model.predict(processed_image_scaled)[0]
        probability = model.predict_proba(processed_image_scaled)[0]
        
        return prediction, probability
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None, None

def get_confidence_class(confidence):
    """Get CSS class for confidence level."""
    if confidence >= 0.8:
        return "confidence-high"
    elif confidence >= 0.6:
        return "confidence-medium"
    else:
        return "confidence-low"

def create_confidence_chart(probabilities):
    """Create a confidence chart."""
    labels = ['No Kidney Stone', 'Kidney Stone Detected']
    colors = ['#28a745', '#dc3545']
    
    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=probabilities,
            marker_color=colors,
            text=[f'{p:.1%}' for p in probabilities],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Prediction Confidence",
        xaxis_title="Prediction",
        yaxis_title="Confidence",
        yaxis=dict(range=[0, 1]),
        height=400
    )
    
    return fig

def download_results(prediction, confidence, image_name, timestamp):
    """Create downloadable results file."""
    result_text = f"""
Kidney Stone Detection Results
=============================

Image: {image_name}
Analysis Date: {timestamp}
Prediction: {'Kidney Stone Detected' if prediction == 1 else 'No Kidney Stone'}
Confidence: {confidence:.1%}

Note: This is an AI-assisted diagnosis. Please consult with a medical professional for final diagnosis.
"""
    
    return result_text

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">🩺 Kidney Stone Detection</h1>', unsafe_allow_html=True)
    st.markdown("### AI-Powered Medical Image Analysis using Random Forest ML Model")
    
    # Load model
    with st.spinner("Loading ML model..."):
        model, scaler = load_ml_model()
    
    if model is None or scaler is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Upload & Predict", "About", "Model Info"])
    
    if page == "Upload & Predict":
        # Main prediction interface
        st.markdown("### Upload a Kidney Ultrasound Image")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
            help="Upload a kidney ultrasound image for analysis"
        )
        
        if uploaded_file is not None:
            # Validate file
            is_valid, error_msg = validate_image_file(uploaded_file)
            
            if not is_valid:
                st.error(error_msg)
            else:
                # Display original image
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### Original Image")
                    original_image = Image.open(uploaded_file)
                    display_image = resize_image_for_display(original_image)
                    st.image(display_image, caption="Uploaded Image", use_column_width=True)
                
                with col2:
                    st.markdown("#### Enhanced Image")
                    enhanced_image = enhance_image_contrast(original_image)
                    enhanced_display = resize_image_for_display(enhanced_image)
                    st.image(enhanced_display, caption="Enhanced for Analysis", use_column_width=True)
                
                # Make prediction
                if st.button("🔍 Analyze Image", type="primary"):
                    with st.spinner("Analyzing image..."):
                        prediction, probabilities = predict_kidney_stone(model, scaler, original_image)
                    
                    if prediction is not None:
                        # Display results
                        st.markdown("---")
                        st.markdown("## 📊 Analysis Results")
                        
                        # Prediction result
                        confidence = probabilities[prediction]
                        prediction_text = "Kidney Stone Detected" if prediction == 1 else "No Kidney Stone"
                        
                        st.markdown(f"""
                        <div class="prediction-box">
                            <h3>Prediction: {prediction_text}</h3>
                            <p class="{get_confidence_class(confidence)}">Confidence: {confidence:.1%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Confidence chart
                        st.plotly_chart(create_confidence_chart(probabilities), use_container_width=True)
                        
                        # Detailed results
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("#### Detailed Probabilities")
                            prob_df = pd.DataFrame({
                                'Condition': ['No Kidney Stone', 'Kidney Stone Detected'],
                                'Probability': probabilities,
                                'Percentage': [f"{p:.1%}" for p in probabilities]
                            })
                            st.dataframe(prob_df, use_container_width=True)
                        
                        with col2:
                            st.markdown("#### Model Information")
                            st.info(f"""
                            **Model Type:** Random Forest Classifier
                            **Accuracy:** 99.7%
                            **Input Size:** 224x224 pixels
                            **Analysis Time:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                            """)
                        
                        # Download results
                        st.markdown("---")
                        st.markdown("### 📥 Download Results")
                        
                        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
                        result_text = download_results(prediction, confidence, uploaded_file.name, timestamp)
                        
                        st.download_button(
                            label="Download Analysis Report",
                            data=result_text,
                            file_name=f"kidney_stone_analysis_{timestamp}.txt",
                            mime="text/plain"
                        )
                    else:
                        st.error("Failed to analyze the image. Please try again.")
    
    elif page == "About":
        st.markdown("## About This Application")
        
        st.markdown("""
        ### 🎯 Purpose
        This application uses machine learning to detect kidney stones in ultrasound images. 
        It's designed to assist medical professionals in making quick and accurate diagnoses.
        
        ### 🔬 Technology
        - **Machine Learning Model:** Random Forest Classifier
        - **Accuracy:** 99.7%
        - **Framework:** Streamlit
        - **Image Processing:** OpenCV and PIL
        - **Visualization:** Plotly
        
        ### 📊 Dataset
        The model was trained on the Kidney Ultrasound Images dataset from Kaggle:
        - **Source:** https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone/data
        - **Classes:** Stone and No-Stone
        - **Image Format:** Ultrasound images
        
        ### ⚠️ Important Notice
        This application is for research and educational purposes. 
        **It should not be used as a substitute for professional medical diagnosis.**
        Always consult with qualified healthcare professionals for medical decisions.
        
        ### 🛠️ Features
        - **Image Upload:** Support for multiple image formats
        - **Real-time Analysis:** Fast prediction within seconds
        - **Confidence Scoring:** Detailed probability analysis
        - **Image Enhancement:** Automatic contrast improvement
        - **Result Export:** Download analysis reports
        - **Responsive Design:** Works on desktop and mobile
        """)
    
    elif page == "Model Info":
        st.markdown("## Model Information")
        
        st.markdown("### 🧠 Random Forest Classifier")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            #### Model Specifications
            - **Algorithm:** Random Forest
            - **Accuracy:** 99.7%
            - **Input Size:** 224x224 pixels
            - **Features:** 150,528 (flattened image)
            - **Preprocessing:** StandardScaler normalization
            """)
        
        with col2:
            st.markdown("""
            #### Performance Metrics
            - **Training Time:** ~5 minutes
            - **Prediction Time:** < 1 second
            - **Memory Usage:** ~50MB
            - **Supported Formats:** JPG, PNG, JPEG, BMP, TIFF
            """)
        
        st.markdown("### 📈 Model Architecture")
        
        # Create a simple diagram
        st.code("""
        Input Image (224x224x3)
                ↓
        Flatten to 1D Array (150,528 features)
                ↓
        StandardScaler Normalization
                ↓
        Random Forest Classifier
                ↓
        Output: [No Stone, Stone] Probabilities
        """, language="text")
        
        st.markdown("### 🔧 Preprocessing Pipeline")
        
        st.markdown("""
        1. **Image Loading:** Load image from uploaded file
        2. **Color Conversion:** Convert to RGB format
        3. **Resizing:** Resize to 224x224 pixels
        4. **Normalization:** Scale pixel values to [0, 1]
        5. **Flattening:** Convert to 1D array for Random Forest
        6. **Scaling:** Apply StandardScaler normalization
        """)

if __name__ == "__main__":
    main()
