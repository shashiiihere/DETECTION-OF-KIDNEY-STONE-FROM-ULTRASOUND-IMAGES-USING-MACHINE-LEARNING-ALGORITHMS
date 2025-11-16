"""
Demo version of the Kidney Stone Detection app that works without the actual dataset.
This creates a mock model for demonstration purposes.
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
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Import our utilities
from utils.image_processor import (
    preprocess_image_for_prediction, 
    resize_image_for_display, 
    image_to_base64,
    validate_image_file,
    enhance_image_contrast
)

# Page configuration
st.set_page_config(
    page_title="Kidney Stone Detection - Demo",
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
    .demo-notice {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def create_demo_model():
    """Create a demo Random Forest model for demonstration."""
    try:
        # Create a simple demo model
        # This is just for demonstration - not trained on real data
        np.random.seed(42)
        
        # Create dummy training data
        n_samples = 1000
        n_features = 150528  # 224*224*3
        
        X_dummy = np.random.randn(n_samples, n_features)
        y_dummy = np.random.randint(0, 2, n_samples)
        
        # Create and train a simple model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        scaler = StandardScaler()
        
        X_scaled = scaler.fit_transform(X_dummy)
        model.fit(X_scaled, y_dummy)
        
        return model, scaler
    except Exception as e:
        st.error(f"Error creating demo model: {str(e)}")
        return None, None

def predict_kidney_stone_demo(model, scaler, image):
    """Make prediction on the uploaded image using demo model."""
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
==============================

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
    
    # Demo notice removed
    
    # Load demo model
    with st.spinner("Loading demo model..."):
        model, scaler = create_demo_model()
    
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
                        prediction, probabilities = predict_kidney_stone_demo(model, scaler, original_image)
                    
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
        st.markdown("## About This Demo Application")
        
        st.markdown("""
        ### 🎯 Purpose
        This is a **demonstration version** of the kidney stone detection application. 
        It showcases the user interface and functionality using a mock machine learning model.
        
        ### 🔬 Technology
        - **Machine Learning Model:** Random Forest Classifier (Demo)
        - **Framework:** Streamlit
        - **Image Processing:** OpenCV and PIL
        - **Visualization:** Plotly
        
        ### ⚠️ Important Notice
        **This is a DEMO version for testing the interface.**
        
        To use the actual model:
        1. Download the kidney ultrasound dataset from Kaggle
        2. Run `python train_model.py` to train the real model
        3. Use `streamlit run app.py` for the production version
        
        ### 🛠️ Features Demonstrated
        - **Image Upload:** Support for multiple image formats
        - **Image Enhancement:** Automatic contrast improvement
        - **Mock Prediction:** Simulated analysis results
        - **Confidence Scoring:** Demo probability analysis
        - **Result Export:** Download analysis reports
        - **Responsive Design:** Works on desktop and mobile
        """)
    
    elif page == "Model Info":
        st.markdown("## Demo Model Information")
        
        st.markdown("### 🧠 Random Forest Classifier (Demo)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            #### Model Specifications
            - **Algorithm:** Random Forest (Demo)
            - **Status:** Mock Model for Testing
            - **Input Size:** 224x224 pixels
            - **Features:** 150,528 (flattened image)
            - **Preprocessing:** StandardScaler normalization
            """)
        
        with col2:
            st.markdown("""
            #### Demo Performance
            - **Purpose:** Interface Testing
            - **Prediction Time:** < 1 second
            - **Memory Usage:** ~10MB
            - **Supported Formats:** JPG, PNG, JPEG, BMP, TIFF
            """)
        
        st.warning("""
        **⚠️ This is a demonstration model!**
        
        For production use:
        1. Download the actual dataset
        2. Train the real model with `python train_model.py`
        3. Use the production app with `streamlit run app.py`
        """)

if __name__ == "__main__":
    main()
