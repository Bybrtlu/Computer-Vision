@echo off
cd /d "%~dp0"
rem For NVIDIA graphics cards. For GTX 10 series and older, change cu130 to cu126.
set CUDA=cu130
if not exist .venv\Scripts\python.exe (
    python -m venv .venv || goto error
)
if not exist .venv\ready.txt (
    .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/%CUDA% || goto error
    .venv\Scripts\python -m pip install ultralytics PyQt6 pyyaml || goto error
    echo ok> .venv\ready.txt
)
.venv\Scripts\python cvtrainingproject.py || goto error
exit /b
:error
echo Something went wrong. Check the message above.
pause
