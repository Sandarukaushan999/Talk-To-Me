# PowerShell script to set up Python 3.10 environment with MediaPipe
# Run this from PowerShell: .\setup_mediapipe.ps1

Write-Host "=== MediaPipe Setup Script ===" -ForegroundColor Cyan
Write-Host ""

# Check if Python 3.10 is available
Write-Host "Checking for Python 3.10..." -ForegroundColor Yellow
$python310 = Get-Command py -ErrorAction SilentlyContinue
if (-not $python310) {
    Write-Host "ERROR: 'py' launcher not found. Please install Python 3.10 first." -ForegroundColor Red
    Write-Host "Download from: https://www.python.org/downloads/release/python-31011/" -ForegroundColor Yellow
    exit 1
}

$pyVersion = py -3.10 --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python 3.10 not found. Please install Python 3.10." -ForegroundColor Red
    exit 1
}

Write-Host "Found: $pyVersion" -ForegroundColor Green
Write-Host ""

# Navigate to ml directory
Set-Location -Path "$PSScriptRoot\ml"

# Create virtual environment
Write-Host "Creating virtual environment..." -ForegroundColor Yellow
if (Test-Path "ml-env") {
    Write-Host "ml-env already exists. Removing old one..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force "ml-env"
}

py -3.10 -m venv ml-env
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to create virtual environment" -ForegroundColor Red
    exit 1
}

Write-Host "Virtual environment created!" -ForegroundColor Green
Write-Host ""

# Activate and install packages
Write-Host "Activating environment and installing packages..." -ForegroundColor Yellow
& ".\ml-env\Scripts\Activate.ps1"

# Upgrade pip
python -m pip install --upgrade pip --quiet

# Install packages
Write-Host "Installing TensorFlow 2.10.1..." -ForegroundColor Yellow
pip install tensorflow==2.10.1 --quiet

Write-Host "Installing MediaPipe 0.9.1.0..." -ForegroundColor Yellow
pip install mediapipe==0.9.1.0 --quiet

Write-Host "Installing other dependencies..." -ForegroundColor Yellow
pip install opencv-python==4.8.0.76 numpy==1.24.3 scikit-learn==1.3.0 pandas==2.0.3 matplotlib==3.7.2 --quiet

Write-Host ""
Write-Host "=== Verification ===" -ForegroundColor Cyan
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
python -c "import mediapipe as mp; print('MediaPipe:', mp.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"

Write-Host ""
Write-Host "=== Setup Complete! ===" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. Activate the environment: cd ml && .\ml-env\Scripts\activate" -ForegroundColor White
Write-Host "2. Test MediaPipe: python -m src.data_collection --gesture test --num-samples 5" -ForegroundColor White
Write-Host "3. Collect training data: python -m src.data_collection --gesture good --num-samples 100" -ForegroundColor White
Write-Host "4. Train model: python -m src.training --model-type lstm" -ForegroundColor White
Write-Host ""
Write-Host "See SETUP_MEDIAPIPE.md for detailed instructions." -ForegroundColor Yellow



