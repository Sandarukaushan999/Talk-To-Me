# Quick fix script for MediaPipe skeleton lines issue
Write-Host "=== Fixing MediaPipe for Hand Skeleton Lines ===" -ForegroundColor Cyan
Write-Host ""

cd D:\Talk-To-Me\ml

# Check if ml-env exists
if (Test-Path "ml-env") {
    Write-Host "Found ml-env, checking MediaPipe..." -ForegroundColor Yellow
    
    # Try to activate and check
    & ".\ml-env\Scripts\python.exe" -c "import mediapipe as mp; print(mp.__version__)" 2>&1 | Out-Null
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Activating ml-env..." -ForegroundColor Yellow
        & ".\ml-env\Scripts\Activate.ps1"
        
        Write-Host "Uninstalling wrong MediaPipe version..." -ForegroundColor Yellow
        & ".\ml-env\Scripts\pip.exe" uninstall mediapipe -y
        
        Write-Host "Installing MediaPipe 0.9.1.0..." -ForegroundColor Yellow
        & ".\ml-env\Scripts\pip.exe" install mediapipe==0.9.1.0
        
        Write-Host ""
        Write-Host "Verifying installation..." -ForegroundColor Yellow
        & ".\ml-env\Scripts\python.exe" -c "import mediapipe as mp; print('Version:', mp.__version__); print('Has solutions:', hasattr(mp, 'solutions'))"
        
        Write-Host ""
        Write-Host "=== Fixed! ===" -ForegroundColor Green
        Write-Host "Now run: python -m src.data_collection --gesture help --num-samples 5" -ForegroundColor Cyan
    } else {
        Write-Host "ml-env has issues. Recreating..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force "ml-env"
    }
}

# If no ml-env or it was broken, create new one
if (-not (Test-Path "ml-env")) {
    Write-Host "Creating new ml-env with Python 3.10..." -ForegroundColor Yellow
    
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.10 -m venv ml-env
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: Failed to create venv. Make sure Python 3.10 is installed." -ForegroundColor Red
            exit 1
        }
    } else {
        Write-Host "ERROR: 'py' launcher not found. Install Python 3.10 first." -ForegroundColor Red
        exit 1
    }
    
    Write-Host "Installing packages..." -ForegroundColor Yellow
    & ".\ml-env\Scripts\pip.exe" install --upgrade pip
    & ".\ml-env\Scripts\pip.exe" install tensorflow==2.10.1 mediapipe==0.9.1.0 opencv-python==4.8.0.76 numpy==1.24.3 scikit-learn==1.3.0 pandas==2.0.3 matplotlib==3.7.2
    
    Write-Host ""
    Write-Host "Verifying MediaPipe..." -ForegroundColor Yellow
    & ".\ml-env\Scripts\python.exe" -c "import mediapipe as mp; print('Version:', mp.__version__); print('Has solutions:', hasattr(mp, 'solutions'))"
}

Write-Host ""
Write-Host "=== Done! ===" -ForegroundColor Green
Write-Host "Next: Activate ml-env and test:" -ForegroundColor Cyan
Write-Host "  .\ml-env\Scripts\activate" -ForegroundColor White
Write-Host "  python -m src.data_collection --gesture test --num-samples 5" -ForegroundColor White



