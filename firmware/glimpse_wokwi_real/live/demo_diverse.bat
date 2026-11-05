@echo off
REM GLIMPSE demo - DIVERSE held-out stream (replaces demo_replay for a richer confusion matrix)
REM ~4000 shuffled rows: all 9 devices x all 11 classes, last 15%% of each capture.
REM NOT provably unseen - NB11 sampled each WHOLE capture, so ~5%% of these rows were trained on.
REM Use demo_heldout.csv (K2) when a defensible on-device accuracy number is needed.
REM Benign and attack interleave, so TP/TN/FP/FN all accumulate. Loops forever.
REM Needs demo_diverse.csv (make it with export_diverse_stream.py on Kaggle).
REM Usage: double-click, or  demo_diverse.bat COM7
setlocal
set PORT=%1
if "%PORT%"=="" set PORT=COM5
if not exist demo_diverse.csv (
  echo.
  echo  demo_diverse.csv not found.
  echo  Run the snippet in export_diverse_stream.py on Kaggle and put the CSV here.
  echo.
  pause
  exit /b 1
)
echo.
echo  GLIMPSE - diverse held-out N-BaIoT stream   port=%PORT%
echo  All 9 devices x 11 classes, shuffled, endless. Ctrl+C to stop.
echo  Opening http://127.0.0.1:8000  (close the Arduino Serial Monitor first)
echo.
start "" http://127.0.0.1:8000
python live_dashboard.py --port %PORT% --csv demo_diverse.csv --loop --rate 10
