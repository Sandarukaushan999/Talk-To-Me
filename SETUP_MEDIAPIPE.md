# MediaPipe Setup Guide - Fix Gesture Recognition

This guide will help you set up a proper Python 3.10 environment with MediaPipe working, so your gesture recognition system can actually "see" hands and distinguish between gestures.

## Why This Is Needed

Currently, MediaPipe is disabled due to version conflicts, which means:
- All training data has **zero landmarks** (no hand information)
- The model can't distinguish between gestures
- Predictions are unreliable

## Step 1: Install Python 3.10

If you don't have Python 3.10 installed:

1. Download Python 3.10 from: https://www.python.org/downloads/release/python-31011/
2. During installation, check "Add Python to PATH"
3. Verify installation:
   ```powershell
   py -3.10 --version
   ```

## Step 2: Create ML Virtual Environment (Python 3.10)

```powershell
cd D:\Talk-To-Me\ml

# Create venv with Python 3.10
py -3.10 -m venv ml-env

# Activate it
.\ml-env\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip
```

## Step 3: Install Compatible Packages

Install versions that work together (MediaPipe 0.9.x + TensorFlow 2.10.x):

```powershell
# Make sure you're in the ml-env
.\ml-env\Scripts\activate

# Install compatible versions
pip install tensorflow==2.10.1
pip install mediapipe==0.9.1.0
pip install opencv-python==4.8.0.76
pip install numpy==1.24.3
pip install scikit-learn==1.3.0
pip install pandas==2.0.3
pip install matplotlib==3.7.2

# Verify MediaPipe works
python -c "import mediapipe as mp; print('MediaPipe version:', mp.__version__)"
```

You should see: `MediaPipe version: 0.9.1.0`

## Step 4: Test Data Collection with Real Landmarks

```powershell
cd D:\Talk-To-Me\ml
.\ml-env\Scripts\activate

# Test with a small sample
python -m src.data_collection --gesture test --num-samples 5
```

**What to look for:**
- You should see: `✓ MediaPipe solutions API detected - using Holistic for hand tracking`
- When you show your hand, you should see **green/blue hand skeleton lines** drawn on the video
- If you see zeros or no hand tracking, MediaPipe isn't working properly

## Step 5: Collect New Training Data

**IMPORTANT:** Delete your old zero-landmark data first, then collect fresh data with real landmarks:

```powershell
cd D:\Talk-To-Me\ml
.\ml-env\Scripts\activate

# Backup old data (optional)
# Move-Item data\processed data\processed_backup

# Delete old zero-landmark data
Remove-Item -Recurse -Force data\processed\good
Remove-Item -Recurse -Force data\processed\help
Remove-Item -Recurse -Force data\processed\hello

# Collect fresh data with REAL landmarks (50-100 samples per gesture)
python -m src.data_collection --gesture good --num-samples 100
python -m src.data_collection --gesture help --num-samples 100
python -m src.data_collection --gesture hello --num-samples 100
```

**Tips:**
- Press **SPACE** to start recording each sample
- Hold the gesture steady for ~1 second while recording
- Make sure your hand is clearly visible with good lighting
- You should see hand skeleton lines drawn on the video (this confirms MediaPipe is working)

## Step 6: Train Model with Real Data

```powershell
cd D:\Talk-To-Me\ml
.\ml-env\Scripts\activate

python -m src.training --model-type lstm
```

You should see much better training metrics now (accuracy should be >80% instead of ~66%).

## Step 7: Set Up Backend Environment

The backend also needs MediaPipe to extract landmarks at runtime:

```powershell
cd D:\Talk-To-Me\backend

# Option A: Use the same ml-env (recommended)
# Just activate ml-env and install backend requirements there
cd D:\Talk-To-Me\ml
.\ml-env\Scripts\activate
cd ..\backend
pip install -r requirements.txt

# Option B: Create separate backend env with Python 3.10
# py -3.10 -m venv backend-env
# .\backend-env\Scripts\activate
# pip install -r requirements.txt
# pip install mediapipe==0.9.1.0  # Add MediaPipe
```

## Step 8: Run Backend with MediaPipe

```powershell
cd D:\Talk-To-Me\backend

# Activate the environment with MediaPipe
# (Use ml-env or backend-env from Step 7)
.\ml-env\Scripts\activate  # or .\backend-env\Scripts\activate

python -m uvicorn app.main:app --reload
```

**Check the logs:**
- You should see: `✓ MediaPipe solutions API detected - hand tracking enabled`
- NOT: `⚠ MediaPipe is disabled`

## Step 9: Test Frontend

1. Make sure frontend is running: `cd frontend && npm run dev`
2. Open browser and show gestures
3. You should now see:
   - Hand skeleton lines drawn on the video (MediaPipe working!)
   - Accurate gesture recognition
   - Only predictions when you actually show gestures
   - "Can't guess" when no gesture is shown

## Troubleshooting

### MediaPipe still not working?
- Verify Python version: `python --version` should show 3.10.x
- Check MediaPipe version: `python -c "import mediapipe; print(mediapipe.__version__)"` should be 0.9.1.0
- Try reinstalling: `pip uninstall mediapipe && pip install mediapipe==0.9.1.0`

### Camera not opening?
- Close other apps using the camera (Zoom, Teams, etc.)
- Check Windows camera permissions
- Try camera index 1: modify `data_collection.py` to try `cv2.VideoCapture(1)`

### Model still inaccurate?
- Make sure you collected NEW data after enabling MediaPipe
- Check that hand skeleton lines appeared during data collection
- Collect more samples (100-200 per gesture)
- Ensure consistent lighting and hand positioning

## Summary

The key steps are:
1. ✅ Python 3.10 environment
2. ✅ Install mediapipe==0.9.1.0 + tensorflow==2.10.1
3. ✅ Collect NEW training data with real landmarks
4. ✅ Retrain model
5. ✅ Run backend in same environment
6. ✅ Test and enjoy accurate gesture recognition!



