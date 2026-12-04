# Recreate the environment from environment.yml.
# The working environment was cloned from rml_dinov3, so this script is only
# needed on another machine.
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$conda = Get-Command conda.exe -ErrorAction SilentlyContinue
if (-not $conda) {
    throw "conda.exe was not found on PATH. Install Miniconda/Anaconda before creating the environment."
}
& $conda.Source env create -n txfp_dinov3 -f (Join-Path $projectRoot "environment.yml")
