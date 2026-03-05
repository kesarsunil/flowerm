"""
Flower Classification Model Training Script
This script trains a CNN model to recognize 16 different types of flowers
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
DATASET_PATH = r'c:\Users\kesha\OneDrive\Desktop\New folder (9)\flowers'

print("=" * 60)
print("Flower Classification Model Training")
print("=" * 60)

# Get flower categories
flower_categories = sorted([d for d in os.listdir(DATASET_PATH) 
                           if os.path.isdir(os.path.join(DATASET_PATH, d))])
num_classes = len(flower_categories)

print(f"\nFound {num_classes} flower categories:")
for i, category in enumerate(flower_categories, 1):
    count = len(os.listdir(os.path.join(DATASET_PATH, category)))
    print(f"  {i}. {category}: {count} images")

# Data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2  # 20% for validation
)

# Only rescaling for validation
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

print("\nLoading training data...")
train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

print("Loading validation data...")
validation_generator = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Save class indices for later use
class_indices = train_generator.class_indices
print(f"\nClass indices: {class_indices}")

# Build the CNN model
print("\nBuilding the model...")
model = keras.Sequential([
    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Third Convolutional Block
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Fourth Convolutional Block
    layers.Conv2D(256, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Fifth Convolutional Block
    layers.Conv2D(512, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Flatten and Dense Layers
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

# Compile the model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Print model summary
print("\nModel Architecture:")
model.summary()

# Callbacks
callbacks = [
    keras.callbacks.ModelCheckpoint(
        'flower_model_best.h5',
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    )
]

# Train the model
print("\n" + "=" * 60)
print("Starting Training...")
print("=" * 60 + "\n")

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator,
    callbacks=callbacks,
    verbose=1
)

# Save the final model
print("\nSaving final model...")
model.save('flower_model_final.h5')
print("Model saved as 'flower_model_final.h5'")

# Save the class labels
import json
# Reverse the dictionary to map indices to class names
index_to_class = {v: k for k, v in class_indices.items()}
with open('flower_classes.json', 'w') as f:
    json.dump(index_to_class, f, indent=4)
print("Class labels saved as 'flower_classes.json'")

# Plot training history
print("\nGenerating training history plots...")
plt.figure(figsize=(12, 4))

# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("Training history plot saved as 'training_history.png'")

# Evaluate the model
print("\n" + "=" * 60)
print("Final Evaluation")
print("=" * 60)
val_loss, val_accuracy = model.evaluate(validation_generator)
print(f"\nValidation Accuracy: {val_accuracy * 100:.2f}%")
print(f"Validation Loss: {val_loss:.4f}")

print("\n" + "=" * 60)
print("Training Complete!")
print("=" * 60)
print("\nFiles created:")
print("  1. flower_model_best.h5 - Best model during training")
print("  2. flower_model_final.h5 - Final trained model")
print("  3. flower_classes.json - Flower class labels")
print("  4. training_history.png - Training visualization")
print("\nYou can now use 'predict_flower.py' to classify new flower images!")
