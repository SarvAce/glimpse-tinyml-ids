@echo off
REM GLIMPSE demo - Tier B fallback: self-contained synthetic benign->scan (no network, no admin)
REM Usage: double-click, or  demo_synth.bat COM7
setlocal
set PORT=%1
if "%PORT%"=="" set PORT=COM5
echo.
echo  GLIMPSE Tier B (synthetic)   port=%PORT%   no network / no admin needed
echo  Opening http://127.0.0.1:8000  (close the Arduino Serial Monitor first)
echo.
start "" http://127.0.0.1:8000
python live_dashboard.py --port %PORT% --synth --rate 4
