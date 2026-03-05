"""
Simple Single Image Prediction
Quick script to test the model on one image
"""

import sys
import os
import json
import numpy as np
from tensorflow import keras
from PIL import Image

def predict_single_image(image_path):
    """Predict flower from a single image"""
    
    # Check if model exists
    if not os.path.exists('flower_model_best.h5'):
        print("Error: Model not found! Please train the model first.")
        print("Run: python train_flower_model.py")
        return
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image '{image_path}' not found!")
        return
    
    print("\nLoading model...")
    model = keras.models.load_model('flower_model_best.h5')
    
    print("Loading class labels...")
    with open('flower_classes.json', 'r') as f:
        class_labels = json.load(f)
    
    print(f"Processing image: {image_path}")
    
    # Load and preprocess image
    img = Image.open(image_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict
    print("Making prediction...")
    predictions = model.predict(img_array, verbose=0)
    predicted_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_idx] * 100
    
    # Get flower name
    flower_name = class_labels[str(predicted_idx)]
    
    # Display result
    print("\n" + "=" * 60)
    print(f"Predicted Flower: {flower_name.upper()}")
    print(f"Confidence: {confidence:.2f}%")
    print("=" * 60)
    
    # Show top 3
    print("\nTop 3 Predictions:")
    top_3_idx = np.argsort(predictions[0])[-3:][::-1]
    for i, idx in enumerate(top_3_idx, 1):
        name = class_labels[str(idx)]
        conf = predictions[0][idx] * 100
        print(f"  {i}. {name}: {conf:.2f}%")
    print()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test_single_image.py <path_to_image>")
        print("\nExample:")
        print("  python test_single_image.py flowers/rose/image.jpg")
    else:
        predict_single_image(sys.argv[1])
