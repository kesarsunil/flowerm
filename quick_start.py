"""
Quick Start Script - Flower Recognition System
Run this script to set up and test the flower recognition system
"""

import subprocess
import sys
import os

def print_header(text):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")

def check_requirements():
    """Check if required packages are installed"""
    print_header("Checking Requirements")
    
    required_packages = ['tensorflow', 'numpy', 'PIL', 'matplotlib', 'sklearn']
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'PIL':
                __import__('PIL')
            else:
                __import__(package)
            print(f"✓ {package} is installed")
        except ImportError:
            print(f"✗ {package} is NOT installed")
            missing_packages.append(package)
    
    if missing_packages:
        print("\n" + "!" * 70)
        print("  MISSING PACKAGES DETECTED")
        print("!" * 70)
        print("\nPlease install the required packages:")
        print("  pip install -r requirements.txt")
        print("\nOr install individually:")
        for pkg in missing_packages:
            print(f"  pip install {pkg if pkg != 'PIL' else 'pillow'}")
        return False
    else:
        print("\n✓ All required packages are installed!")
        return True

def main():
    """Main quick start function"""
    print_header("FLOWER RECOGNITION SYSTEM - QUICK START")
    
    print("Welcome to the Flower Recognition System!")
    print("\nThis system can recognize 16 types of flowers:")
    print("  • Astilbe         • Bellflower      • Black-eyed Susan")
    print("  • Calendula       • California Poppy • Carnation")
    print("  • Common Daisy    • Coreopsis       • Daffodil")
    print("  • Dandelion       • Iris            • Magnolia")
    print("  • Rose            • Sunflower       • Tulip")
    print("  • Water Lily")
    
    # Check requirements
    if not check_requirements():
        return
    
    # Check if model exists
    print_header("Checking for Trained Model")
    
    model_exists = os.path.exists('flower_model_best.h5')
    
    if model_exists:
        print("✓ Trained model found: flower_model_best.h5")
        print("\nYou can skip training and go directly to prediction!")
    else:
        print("✗ No trained model found")
        print("\nYou need to train the model first.")
    
    # Menu
    print_header("What would you like to do?")
    print("1. Train the model (required before first use)")
    print("2. Predict flower from image")
    print("3. View README documentation")
    print("4. Exit")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == '1':
        print_header("Starting Model Training")
        print("This may take 30-60 minutes depending on your hardware...")
        print("\nPress Ctrl+C to cancel\n")
        input("Press Enter to start training...")
        try:
            subprocess.run([sys.executable, 'train_flower_model.py'])
        except KeyboardInterrupt:
            print("\n\nTraining cancelled by user.")
    
    elif choice == '2':
        if not model_exists:
            print("\n" + "!" * 70)
            print("  ERROR: Model not trained yet!")
            print("!" * 70)
            print("\nPlease train the model first (Option 1)")
        else:
            print_header("Starting Flower Prediction")
            try:
                subprocess.run([sys.executable, 'predict_flower.py'])
            except KeyboardInterrupt:
                print("\n\nPrediction cancelled by user.")
    
    elif choice == '3':
        print_header("README Documentation")
        if os.path.exists('README.md'):
            with open('README.md', 'r', encoding='utf-8') as f:
                print(f.read())
        else:
            print("README.md not found!")
    
    elif choice == '4':
        print("\nGoodbye! Thank you for using the Flower Recognition System.")
    
    else:
        print("\nInvalid choice. Please run the script again.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n\nAn error occurred: {e}")
        print("Please check the error message above and try again.")
