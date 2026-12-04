$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$conda = Get-Command conda.exe -ErrorAction SilentlyContinue
if (-not $conda) {
    throw "conda.exe was not found on PATH. Install Miniconda/Anaconda or run the project interpreter directly."
}
& $conda.Source "shell.powershell" "hook" | Out-String | Invoke-Expression
conda activate txfp_dinov3
$env:PYTHONPATH = Join-Path $projectRoot "src"
$env:RFFI_PROJECT_ROOT = $projectRoot
Write-Host "Activated txfp_dinov3. Project: $projectRoot"
