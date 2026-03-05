@echo off
echo ====================================
echo Flower Recognition System - Setup
echo ====================================
echo.
echo Installing required packages...
echo.
pip install -r requirements.txt
echo.
echo ====================================
echo Installation Complete!
echo ====================================
echo.
echo Next steps:
echo 1. Run: python train_flower_model.py (to train the model)
echo 2. Run: python predict_flower.py (to predict flowers)
echo.
echo Or run: python quick_start.py (for interactive menu)
echo.
pause
