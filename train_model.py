"""
Script to train the Random Forest model for kidney stone detection.
"""

import os
import sys
import numpy as np
from utils.data_loader import prepare_data_for_training, save_model
from utils.model_trainer import train_random_forest, plot_confusion_matrix, plot_feature_importance, evaluate_model


def main():
    """Main training function."""
    
    # Set paths
    data_dir = "data/kidney-ultrasound-images-stone-and-no-stone"
    model_dir = "models"
    
    # Create model directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    # Check if data directory exists
    if not os.path.exists(data_dir):
        print(f"Error: Data directory {data_dir} not found!")
        print("Please download the dataset from:")
        print("https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone/data")
        print("And extract it to the 'data' directory.")
        return
    
    try:
        # Prepare data
        print("Preparing data...")
        X_train, X_test, y_train, y_test = prepare_data_for_training(data_dir)
        
        # Train model
        print("Training Random Forest model...")
        model, scaler, accuracy = train_random_forest(X_train, X_test, y_train, y_test)
        
        # Evaluate model
        print("Evaluating model...")
        metrics = evaluate_model(model, scaler, X_test, y_test)
        
        # Save model and scaler
        model_path = os.path.join(model_dir, "random_forest_model.joblib")
        scaler_path = os.path.join(model_dir, "scaler.joblib")
        save_model(model, scaler, model_path, scaler_path)
        
        # Plot confusion matrix
        plot_confusion_matrix(y_test, metrics['predictions'], 
                            save_path=os.path.join(model_dir, "confusion_matrix.png"))
        
        # Plot feature importance (top 20)
        plot_feature_importance(model, top_n=20, 
                              save_path=os.path.join(model_dir, "feature_importance.png"))
        
        print(f"\nTraining completed successfully!")
        print(f"Final accuracy: {accuracy:.4f}")
        print(f"Model saved to: {model_path}")
        print(f"Scaler saved to: {scaler_path}")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        return


if __name__ == "__main__":
    main()
