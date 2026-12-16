@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PATH=%~dp0.local\node22;%PATH%"
node tools/launch-studio.cjs
if errorlevel 1 pause
