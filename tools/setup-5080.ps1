# Windows x64. Run from a fresh clone. -CheckOnly makes no network requests.
[CmdletBinding()]
param([switch]$CheckOnly, [switch]$SkipWeights)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = '1'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:YEOUL_LOW_VRAM = '1'
if (-not $env:SEETHROUGH_MODELS) {
    $env:SEETHROUGH_MODELS = Join-Path $PWD '.local\models\see-through'
}
$py = '.local\seethrough-venv\Scripts\python.exe'
$see = '.local\see-through'
$commit = 'fc4440db7c076518e313f378e28b1504e9886a95'
function Invoke-YeoulStep {
    $Exe = $args[0]
    $Arguments = $args[1..($args.Length-1)]
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}
function Confirm-YeoulSource {
    $rev = git -C $see rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $rev -ne $commit) {
        throw "Unexpected See-through checkout. Keep your changes and use a fresh clone. Expected $commit"
    }
}
foreach ($exe in @('git','node','npm.cmd','uv','nvidia-smi')) {
    Get-Command $exe -ErrorAction Stop | Out-Null
}
if ((node --version) -notmatch '^v22\.') { throw 'Install Node.js 22 x64' }
if (-not $CheckOnly) {
    Invoke-YeoulStep npm.cmd ci
    New-Item -ItemType Directory -Force -Path '.local','.venv' | Out-Null
    if (-not (Test-Path $see)) {
        Invoke-YeoulStep git clone https://github.com/shitagaki-lab/see-through.git $see
        Invoke-YeoulStep git -C $see checkout --detach $commit
    }
    Confirm-YeoulSource
    if (-not (Test-Path "$see\assets")) {
        Copy-Item -LiteralPath "$see\common\assets" -Recurse -Destination "$see\assets"
    }
    if (-not (Test-Path $py)) {
        Invoke-YeoulStep uv venv --python 3.12 --no-project .local/seethrough-venv
    }
    Invoke-YeoulStep uv pip install --python $py torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index https://download.pytorch.org/whl/cu128
    Invoke-YeoulStep uv pip install --python $py -e "$see/common" -e "$see/annotators" -r tools/requirements-auto.txt imageio-ffmpeg
    $header = '.venv\PurismCore.h'
    if (-not (Test-Path $header)) {
        Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/SakuraMotion/PurismCore/releases/download/v1.1.0/PurismCoreBundle-v1.1.0.h' -OutFile $header
    }
    if ((Get-FileHash -LiteralPath $header -Algorithm SHA256).Hash -ne '56387C85C5978DA63E364492BB50ECD4220F9998E27A376691D15C1DE51C3913') {
        throw 'Wrong Purism Core header hash'
    }
    if (-not (Test-Path '.venv\psm.dll')) {
        Invoke-YeoulStep uv run --no-project --python 3.12 --with ziglang==0.14.1 python -m ziglang cc -shared -O2 -x c -DPURISM_CORE_IMPLEMENTATION -DPURISM_CORE_DLL -DPSM_COMPAT_VERSION=0x05010000L $header -o .venv/psm.dll
    }
    if (-not $SkipWeights) {
        $download = @'
from huggingface_hub import snapshot_download
from pathlib import Path
import os
for name, revision in [
    ('layerdifforg/seethroughv0.0.2_layerdiff3d', '4477e6ce529bc6a141732e1a55a4932176db3b89'),
    ('24yearsold/seethroughv0.0.1_marigold', '4f4ffc46050b6feb764b628859968a26e76e6b6a'),
]:
    snapshot_download(name, revision=revision, local_dir=Path(os.environ['SEETHROUGH_MODELS']) / name.split('/')[-1])
'@
        Invoke-YeoulStep $py -B -c $download
    }
}
Confirm-YeoulSource
Invoke-YeoulStep uv pip check --python $py
$check = @'
import sys, os, torch, torchvision, cv2, psd_tools, diffusers, transformers
from pathlib import Path
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__ == '2.8.0+cu128' and torchvision.__version__ == '0.23.0+cu128'
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(torch.cuda.get_device_name(0), torch.__version__, torch.cuda.get_device_capability(0))
assert 'sm_120' in torch.cuda.get_arch_list()
assert (torch.ones(2,device='cuda')+1).sum().item() == 4
assert Path('node_modules/@napi-rs/canvas').is_dir()
assert Path('.local/see-through/assets').is_dir()
sys.path.insert(0, 'tools')
from live2d_video import default_ffmpeg
import subprocess
subprocess.run([default_ffmpeg(), '-version'], check=True, stdout=subprocess.DEVNULL)
for name in ['seethroughv0.0.2_layerdiff3d','seethroughv0.0.1_marigold']:
    root=Path(os.environ['SEETHROUGH_MODELS'])/name
    files=['model_index.json','unet/diffusion_pytorch_model.safetensors','vae/diffusion_pytorch_model.safetensors','text_encoder/model.safetensors']
    if name.endswith('layerdiff3d'):
        files += ['trans_vae/diffusion_pytorch_model.safetensors','text_encoder_2/model.safetensors']
    for file in files:
        path=root/file
        assert path.is_file() and path.stat().st_size > (1024 if file.endswith('.safetensors') else 0), path
'@
Invoke-YeoulStep $py -B -c $check
Invoke-YeoulStep $py -B native/validate.py .venv/psm.dll
Write-Host 'Ready for the portrait smoke test. See docs/RTX-5080.md.'
