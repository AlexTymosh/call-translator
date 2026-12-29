@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Recording 15 seconds of system audio (WASAPI loopback) ===
echo Keep the Phone Link call active while this runs.
echo.
".venv\Scripts\python.exe" scripts\loopback_test.py --seconds 15 --out "recordings\call_test.wav"
if errorlevel 1 (
  echo.
  echo Recording failed. See the error above.
  pause
  exit /b 1
)
echo.
echo Opening the recording for playback...
start "" "recordings\call_test.wav"
pause
