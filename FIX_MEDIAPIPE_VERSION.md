# Fix: MediaPipe Version Issue

## Problem

You're seeing: **"Can't see hand skeleton lines"**

This is because you have **MediaPipe 0.10.31** installed, but the code needs **MediaPipe 0.9.1.0**.

MediaPipe 0.10.x uses a completely different API (Tasks API) and doesn't have the `solutions` module that this code uses.

## Quick Fix

**If you're using the `ml-env` environment:**

```powershell
cd D:\Talk-To-Me\ml
.\ml-env\Scripts\activate

# Uninstall wrong version
pip uninstall mediapipe -y

# Install correct version
pip install mediapipe==0.9.1.0

# Verify
python -c "import mediapipe as mp; print('Version:', mp.__version__); print('Has solutions:', hasattr(mp, 'solutions'))"
```

You should see:
```
Version: 0.9.1.0
Has solutions: True
```

## Then Test Again

```powershell
cd D:\Talk-To-Me\ml
.\ml-env\Scripts\activate

python -m src.data_collection --gesture test --num-samples 5
```

**Now you should see:**
- `✓ MediaPipe 0.9.1.0 solutions API detected - using Holistic for hand tracking`
- **Green/blue hand skeleton lines** drawn on the video when you show your hand

## If You Don't Have ml-env Yet

Run the setup script first:

```powershell
cd D:\Talk-To-Me
.\setup_mediapipe.ps1
```

This will create the environment with the correct MediaPipe version.

## Why This Happens

The setup script installs `mediapipe==0.9.1.0`, but if you installed MediaPipe manually or pip upgraded it, you might have gotten version 0.10.x which is incompatible.

**Always use MediaPipe 0.9.1.0 for this project!**



