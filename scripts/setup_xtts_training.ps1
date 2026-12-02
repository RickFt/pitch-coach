param(
  [string]$ProjectRoot = ".",
  [string]$Py311 = "python"
)

$ErrorActionPreference = "Stop"

if (!(Test-Path $Py311)) {
  throw "Python 3.11 introuvable: $Py311"
}

Set-Location $ProjectRoot

if (!(Test-Path ".venv311")) {
  & $Py311 -m venv .venv311
}

$Py = Join-Path $ProjectRoot ".venv311\Scripts\python.exe"

& $Py -m pip install --upgrade pip setuptools wheel
& $Py -m pip install "TTS==0.22.0" "trainer==0.0.36" "coqpit==0.0.17"
& $Py -m pip uninstall -y torchcodec
& $Py -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cpu torch==2.3.1 torchaudio==2.3.1
& $Py -m pip install --force-reinstall "transformers==4.41.2" "tokenizers==0.19.1" "networkx<3"

Write-Host "XTTS training env ready: $Py"
Write-Host "Next:"
Write-Host "  $Py -m src.scripts.prepare_tts_finetune_dataset --raw-root data/raw_piper_fr_v2 --out-root data/tts_finetune --ffmpeg-exe ffmpeg"
Write-Host "  $Py -m src.scripts.run_coqui_finetune --dataset-root data/tts_finetune --output-dir models/coqui_xtts_finetuned --dry-run"
