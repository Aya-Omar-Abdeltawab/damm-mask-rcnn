@echo off
rem Double-click to start the demo. The first run installs the packages (about 3 GB).
setlocal
cd /d "%~dp0"
if not defined DAMM_ENV set "DAMM_ENV=%USERPROFILE%\.damm-env"
if not exist "%DAMM_ENV%\ready.txt" (
  echo First run: installing packages. This needs internet and can take a while...
  py -3.12 -m venv "%DAMM_ENV%" || goto :error
  "%DAMM_ENV%\Scripts\python.exe" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 || goto :error
  "%DAMM_ENV%\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
  echo ok> "%DAMM_ENV%\ready.txt"
)
if not exist "weights\DAMM_weights.pth" if not exist "weights\mask_rcnn_mouse.pth" (
  "%DAMM_ENV%\Scripts\python.exe" scripts\download.py --only weights || goto :error
)
"%DAMM_ENV%\Scripts\python.exe" demo.py %* || goto :error
exit /b 0
:error
echo.
echo Something went wrong. Read the message above.
pause
exit /b 1
