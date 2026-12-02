param(
    [string]$PythonCmd = "c:/python313/python.exe",
    [string]$CoquiPythonCmd = ".venv311\Scripts\python.exe",
    [string]$RawRoot = "data/raw_coach_mix",
    [string[]]$SourcePreset = @("yc", "shark_tank", "qvma", "a16z", "dragons_den", "coach_train_mix"),
    [string]$VoicePreset = "fr_female_coach",
    [string]$TTSEngine = "coqui",
    [string]$WhisperModel = "tiny",
    [int]$Limit = 24,
    [string]$LogFile = "data/sources/pipeline_log_coach_mix.jsonl"
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$ffmpegExe = "ffmpeg"
$ffmpegCandidates = @(
    "ffmpeg"
)
foreach ($candidate in $ffmpegCandidates) {
    if ($candidate -eq "ffmpeg") {
        $ffmpegExe = $candidate
        break
    }
    if (Test-Path $candidate) {
        $ffmpegExe = $candidate
        break
    }
}

$commandParams = @(
    "-m", "src.scripts.populate_raw_from_youtube",
    "--raw-root", $RawRoot,
    "--vertical", "investor_pitch",
    "--whisper-model", $WhisperModel,
    "--device", "cpu",
    "--agent-mode",
    "--llm-engine", "fallback",
    "--tts-engine", $TTSEngine,
    "--coqui-python-cmd", $CoquiPythonCmd,
    "--voice-preset", $VoicePreset,
    "--lipsync-engine", "ffmpeg",
    "--ffmpeg-exe", $ffmpegExe,
    "--limit", $Limit,
    "--log-file", $LogFile
)

foreach ($preset in $SourcePreset) {
    $commandParams += @("--source-preset", $preset)
}

Write-Host "Running coach mix pipeline..."
Write-Host "$PythonCmd $($commandParams -join ' ')"
& $PythonCmd @commandParams
