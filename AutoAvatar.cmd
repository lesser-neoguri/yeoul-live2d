@echo off
setlocal
if "%~1"=="" (
  echo Drop a single character PNG onto AutoAvatar.cmd
  pause
  exit /b 1
)
"%~dp0.local\seethrough-venv\Scripts\python.exe" -X utf8 -B "%~dp0tools\auto-avatar.py" "%~f1" --prepare-background
set "result=%errorlevel%"
pause
exit /b %result%
