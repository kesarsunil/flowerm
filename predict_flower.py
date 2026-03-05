"""
Flower Prediction Script
This script loads the trained model and predicts the flower name from an image
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt

# Configuration
MODEL_PATH = 'flower_model_best.h5'  # Using the best model
CLASSES_PATH = 'flower_classes.json'
IMG_SIZE = (224, 224)

def load_model_and_classes():
    """Load the trained model and class labels"""
    print("Loading model...")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        print("Please train the model first by running 'train_flower_model.py'")
        return None, None
    
    model = keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
    
    print("Loading class labels...")
    if not os.path.exists(CLASSES_PATH):
        print(f"Error: Classes file '{CLASSES_PATH}' not found!")
        return None, None
    
    with open(CLASSES_PATH, 'r') as f:
        class_labels = json.load(f)
    print("Class labels loaded successfully!")
    
    return model, class_labels


def preprocess_image(image_path):
    """Load and preprocess the image"""
    try:
        # Load image
        img = Image.open(image_path)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize to model's expected input size
        img = img.resize(IMG_SIZE)
        
        # Convert to numpy array and normalize
        img_array = np.array(img)
        img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, img
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, None


def predict_flower(model, class_labels, image_path, show_plot=True):
    """Predict the flower class from an image"""
    # Preprocess the image
    img_array, original_img = preprocess_image(image_path)
    if img_array is None:
        return None
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx] * 100
    
    # Get class name
    predicted_class = class_labels[str(predicted_class_idx)]
    
    # Get top 3 predictions
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    top_3_predictions = [(class_labels[str(i)], predictions[0][i] * 100) 
                         for i in top_3_indices]
    
    # Display results
    print("\n" + "=" * 60)
    print("Prediction Results")
    print("=" * 60)
    print(f"\nPredicted Flower: {predicted_class.upper()}")
    print(f"Confidence: {confidence:.2f}%")
    print("\nTop 3 Predictions:")
    for i, (flower, conf) in enumerate(top_3_predictions, 1):
        print(f"  {i}. {flower}: {conf:.2f}%")
    print("=" * 60)
    
    # Visualize if requested
    if show_plot:
        plt.figure(figsize=(12, 5))
        
        # Show the image
        plt.subplot(1, 2, 1)
        plt.imshow(original_img)
        plt.title(f'Predicted: {predicted_class}\nConfidence: {confidence:.2f}%', 
                 fontsize=14, fontweight='bold')
        plt.axis('off')
        
        # Show prediction probabilities
        plt.subplot(1, 2, 2)
        flowers = [class_labels[str(i)] for i in top_3_indices]
        confidences = [predictions[0][i] * 100 for i in top_3_indices]
        
        colors = ['green' if i == 0 else 'skyblue' for i in range(len(flowers))]
        plt.barh(flowers, confidences, color=colors)
        plt.xlabel('Confidence (%)', fontsize=12)
        plt.title('Top 3 Predictions', fontsize=14, fontweight='bold')
        plt.xlim(0, 100)
        
        # Add percentage labels on bars
        for i, (flower, conf) in enumerate(zip(flowers, confidences)):
            plt.text(conf + 1, i, f'{conf:.1f}%', va='center')
        
        plt.tight_layout()
        plt.savefig('prediction_result.png', dpi=300, bbox_inches='tight')
        print("\nPrediction visualization saved as 'prediction_result.png'")
        plt.show()
    
    return predicted_class, confidence


def main():
    """Main function to run the flower prediction"""
    print("=" * 60)
    print("FLOWER RECOGNITION SYSTEM")
    print("=" * 60)
    
    # Load model and classes
    model, class_labels = load_model_and_classes()
    if model is None or class_labels is None:
        return
    
    print(f"\nModel can recognize {len(class_labels)} flower types:")
    for idx, name in sorted(class_labels.items(), key=lambda x: int(x[0])):
        print(f"  - {name}")
    
    # Interactive loop
    while True:
        print("\n" + "=" * 60)
        image_path = input("\nEnter the path to the flower image (or 'quit' to exit): ").strip()
        
        if image_path.lower() in ['quit', 'exit', 'q']:
            print("\nThank you for using the Flower Recognition System!")
            break
        
        # Remove quotes if user included them
        image_path = image_path.strip('"').strip("'")
        
        if not os.path.exists(image_path):
            print(f"\nError: File '{image_path}' not found!")
            print("Please check the path and try again.")
            continue
        
        if not image_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            print("\nError: File must be an image (PNG, JPG, JPEG, BMP, or GIF)")
            continue
        
        # Predict
        result = predict_flower(model, class_labels, image_path, show_plot=True)
        
        # Ask if user wants to continue
        continue_choice = input("\nWould you like to classify another image? (yes/no): ").strip().lower()
        if continue_choice not in ['yes', 'y']:
            print("\nThank you for using the Flower Recognition System!")
            break


if __name__ == "__main__":
    main()
