@echo off
REM GLIMPSE demo - Tier B: live wire capture (real packets off an interface)
REM RUN AS ADMINISTRATOR.  Usage: demo_live.bat COM5 Ethernet
setlocal
set PORT=%1
if "%PORT%"=="" set PORT=COM5
set IFACE=%2
if "%IFACE%"=="" set IFACE=Ethernet
echo.
echo  GLIMPSE Tier B - live capture   port=%PORT%  iface=%IFACE%
echo  Must run as Administrator. Only sniff a network you own.
echo  Opening http://127.0.0.1:8000  (close the Arduino Serial Monitor first)
echo.
start "" http://127.0.0.1:8000
python live_dashboard.py --port %PORT% --capture --iface "%IFACE%" --rate 5
