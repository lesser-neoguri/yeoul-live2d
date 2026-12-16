@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not defined SEETHROUGH_MODELS set "SEETHROUGH_MODELS=%CD%\.local\models\see-through"
if not defined YEOUL_STRUCTURE_MODELS set "YEOUL_STRUCTURE_MODELS=%CD%\.local\models\Yeoul-Structure"
set "YEOUL_LOW_VRAM=1"
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
set "CUDA_VISIBLE_DEVICES=0"
set "PORT=8790"
call YeoulStudio.cmd
