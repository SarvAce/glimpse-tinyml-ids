@echo off
REM GLIMPSE demo - Tier A: labeled N-BaIoT replay (correct benign->attack with live accuracy)
REM Usage: double-click, or  demo_replay.bat COM7
setlocal
set PORT=%1
if "%PORT%"=="" set PORT=COM5
REM endless loop of the 5 known real vectors (1 benign + 4 attack). Swap to demo_stream.csv for the big labeled set.
set CSV=demo_raw_labeled.csv
echo.
echo  GLIMPSE Tier A - labeled replay (endless loop)   port=%PORT%  data=%CSV%
echo  Opening http://127.0.0.1:8000  (close the Arduino Serial Monitor first). Ctrl+C to stop.
echo.
start "" http://127.0.0.1:8000
python live_dashboard.py --port %PORT% --csv %CSV% --narrative --loop --rate 3
