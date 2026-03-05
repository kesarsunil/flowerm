@echo off
cls
echo.
echo ═══════════════════════════════════════════════════════════
echo         FLOWER RECOGNITION SYSTEM - COMMANDS
echo ═══════════════════════════════════════════════════════════
echo.
echo ✅ All libraries are installed!
echo.
echo ═══════════════════════════════════════════════════════════
echo   HOW TO RUN - CHOOSE ONE OPTION:
echo ═══════════════════════════════════════════════════════════
echo.
echo.
echo ┌─────────────────────────────────────────────────────────┐
echo │  OPTION 1: EASIEST - Interactive Menu                   │
echo └─────────────────────────────────────────────────────────┘
echo.
echo    Type: python quick_start.py
echo.
echo    This will show you a menu where you can choose to
echo    train or predict with simple number selections.
echo.
echo.
echo ┌─────────────────────────────────────────────────────────┐
echo │  OPTION 2: Step-by-Step                                 │
echo └─────────────────────────────────────────────────────────┘
echo.
echo    STEP 1 - Train (One time, 30-60 minutes):
echo    Type: python train_flower_model.py
echo.
echo    STEP 2 - Predict (Unlimited times, 2 seconds):
echo    Type: python predict_flower.py
echo.
echo.
echo ┌─────────────────────────────────────────────────────────┐
echo │  OPTION 3: Quick Test Single Image                      │
echo └─────────────────────────────────────────────────────────┘
echo.
echo    Type: python test_single_image.py path\to\image.jpg
echo.
echo    Example:
echo    python test_single_image.py flowers\rose\12345.jpg
echo.
echo.
echo ═══════════════════════════════════════════════════════════
echo   WINDOWS SHORTCUTS (Double-Click):
echo ═══════════════════════════════════════════════════════════
echo.
echo    train.bat    - Start training
echo    predict.bat  - Start prediction
echo.
echo.
echo ═══════════════════════════════════════════════════════════
echo   RECOMMENDED FOR FIRST TIME:
echo ═══════════════════════════════════════════════════════════
echo.
echo    1. Type: python quick_start.py
echo    2. Choose option 1 (Train the model)
echo    3. Wait for training to complete
echo    4. Choose option 2 (Predict)
echo.
echo.
echo Press any key to close this window...
pause >nul
