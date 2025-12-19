# Using MediaPipe 0.10.x (Current Available Version)

## Good News!

I've updated the code to work with **MediaPipe 0.10.x** (the version currently available on PyPI). You don't need MediaPipe 0.9.1.0 anymore!

## Quick Setup

```powershell
cd D:\Talk-To-Me\ml

# Activate your environment (or create one if needed)
.\ml-env\Scripts\activate  # or create: py -3.10 -m venv ml-env

# Install MediaPipe (any 0.10.x version works)
pip install mediapipe

# Install other dependencies
pip install tensorflow opencv-python numpy scikit-learn pandas matplotlib

# Test it!
python -m src.data_collection --gesture test --num-samples 5
```

## What Changed

The code now supports **both** MediaPipe APIs:
- **Old API (0.9.x)**: Uses `mp.solutions.holistic` 
- **New API (0.10.x)**: Uses `mp.tasks.python.vision.HandLandmarker`

The script will automatically detect which version you have and use the appropriate API.

## You Should Now See

When you run data collection:
- `✓ MediaPipe 0.10.x Tasks API detected - using HandLandmarker for hand tracking`
- **Green/blue hand skeleton lines** drawn on your hands in the video
- Real landmark data being collected (not zeros!)

## Collect Training Data

```powershell
cd D:\Talk-To-Me\ml
.\ml-env\Scripts\activate

# Delete old zero-landmark data
Remove-Item -Recurse -Force data\processed\good
Remove-Item -Recurse -Force data\processed\help
Remove-Item -Recurse -Force data\processed\hello

# Collect fresh data with REAL landmarks
python -m src.data_collection --gesture good --num-samples 100
python -m src.data_collection --gesture help --num-samples 100
python -m src.data_collection --gesture hello --num-samples 100
```

## Train Model

```powershell
python -m src.training --model-type lstm
```

## Update Backend

The backend code also supports MediaPipe 0.10.x. Just make sure MediaPipe is installed:

```powershell
cd D:\Talk-To-Me\backend
..\ml\ml-env\Scripts\activate  # Use same env
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

You should see: `✓ MediaPipe solutions API detected` or `✓ MediaPipe Tasks API detected`

## That's It!

No more version conflicts - just install MediaPipe and it will work! 🎉



