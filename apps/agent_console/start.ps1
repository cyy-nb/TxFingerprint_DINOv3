param(
    [string]$CondaExe,
    [ValidateRange(1024, 65535)][int]$Port = 8765,
    [switch]$NoBrowser,
    [switch]$InstallShortcut,
    [switch]$ShowErrors
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$url = "http://127.0.0.1:$Port/"
$runsRoot = if ($env:AGENT_CONSOLE_OUTPUT_ROOT) {
    [IO.Path]::GetFullPath($env:AGENT_CONSOLE_OUTPUT_ROOT)
} else {
    Join-Path $projectRoot 'output\agent_runs'
}
$mutex = $null
$ownsMutex = $false

function Find-Conda {
    if ($CondaExe) {
        if (-not (Test-Path -LiteralPath $CondaExe -PathType Leaf)) {
            throw "Conda executable not found: $CondaExe"
        }
        return (Resolve-Path -LiteralPath $CondaExe).Path
    }
    $command = Get-Command conda.exe -ErrorAction SilentlyContinue
    $candidates = @(
        $env:CONDA_EXE
        $(if ($command) { $command.Source })
        "$env:USERPROFILE\miniconda3\Scripts\conda.exe"
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe"
        "$env:LOCALAPPDATA\miniconda3\Scripts\conda.exe"
        "$env:LOCALAPPDATA\anaconda3\Scripts\conda.exe"
        "$env:ProgramData\miniconda3\Scripts\conda.exe"
        "$env:ProgramData\anaconda3\Scripts\conda.exe"
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return $candidate
        }
    }
    throw 'Conda was not found. Use -CondaExe "C:\path\to\Scripts\conda.exe". See apps/agent_console/README.md.'
}

function Test-AgentReady {
    try {
        $health = Invoke-RestMethod -Uri ($url + 'api/health') -TimeoutSec 2
        return $health.status -eq 'ok' -and $health.execution_enabled -eq $true -and
            $null -ne $health.tool_count -and $health.runs_root -eq $runsRoot
    } catch {
        return $false
    }
}

function Test-PortInUse {
    $client = New-Object Net.Sockets.TcpClient
    try {
        $pending = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(1000)) { return $false }
        $client.EndConnect($pending)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Start-LocalModelService {
    $runtimePath = Join-Path $projectRoot 'output\agent_console_local_runtime.json'
    if (-not (Test-Path -LiteralPath $runtimePath)) { return }
    $runtime = Get-Content -LiteralPath $runtimePath -Raw | ConvertFrom-Json
    try {
        $version = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2
        if ($version.version) { return }
    } catch {}
    if (-not (Test-Path -LiteralPath $runtime.executable -PathType Leaf)) {
        Write-Warning 'Local Ollama executable missing. Cloud models remain available.'
        return
    }
    $env:OLLAMA_HOST = '127.0.0.1:11434'
    $env:OLLAMA_MODELS = $runtime.models_dir
    $env:OLLAMA_MAX_LOADED_MODELS = '1'
    $env:OLLAMA_NUM_PARALLEL = '1'
    $env:OLLAMA_FLASH_ATTENTION = if ($runtime.flash_attention) { '1' } else { '0' }
    $env:OLLAMA_KV_CACHE_TYPE = if ($runtime.kv_cache_type) { $runtime.kv_cache_type } else { 'f16' }
    $env:OLLAMA_LLM_LIBRARY = $runtime.llm_library
    $env:OLLAMA_NO_CLOUD = '1'
    $logs = Join-Path $projectRoot ('output\agent_console_service\ollama_' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $logs -Force | Out-Null
    Start-Process -FilePath $runtime.executable -ArgumentList 'serve' -WindowStyle Hidden -WorkingDirectory $projectRoot -RedirectStandardOutput (Join-Path $logs 'server.out.log') -RedirectStandardError (Join-Path $logs 'server.err.log') | Out-Null
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try {
            $version = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2
            if ($version.version) { return }
        } catch {}
        Start-Sleep -Milliseconds 500
    }
    Write-Warning "Local Ollama is not ready. Cloud models remain available. Logs: $logs"
}

try {
    if ($InstallShortcut) {
        $condaPath = Find-Conda
        $desktop = [Environment]::GetFolderPath('Desktop')
        $shortcutPath = Join-Path $desktop 'TxFingerprint Web Agent.lnk'
        if (Test-Path -LiteralPath $shortcutPath) {
            throw "Shortcut already exists: $shortcutPath. Rename it before installing another."
        }
        $shell = New-Object -ComObject WScript.Shell
        $shortcut = $shell.CreateShortcut($shortcutPath)
        $shortcut.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
        $shortcut.Arguments = '-NoLogo -NoProfile -ExecutionPolicy Bypass -File "{0}" -CondaExe "{1}" -Port {2} -ShowErrors' -f $PSCommandPath, $condaPath, $Port
        $shortcut.WorkingDirectory = $projectRoot
        $shortcut.WindowStyle = 7
        $shortcut.Description = 'Start the local TxFingerprint Web Agent and open its page'
        $shortcut.IconLocation = "$env:SystemRoot\System32\shell32.dll,13"
        $shortcut.Save()
        Write-Output "Desktop shortcut created: $shortcutPath"
        exit 0
    }

    $mutex = New-Object Threading.Mutex($false, "Local\TxFingerprint-WebAgent-$Port")
    try {
        $ownsMutex = $mutex.WaitOne(90000)
    } catch [Threading.AbandonedMutexException] {
        $ownsMutex = $true
    }
    if (-not $ownsMutex) { throw 'Another launcher is still starting the server. Please try again shortly.' }

    Start-LocalModelService
    if (-not (Test-AgentReady)) {
        if (Test-PortInUse) {
            throw "Port $Port is occupied by another service or checkout. Nothing was stopped."
        }
        $condaPath = Find-Conda
        $env:RFFI_PROJECT_ROOT = $projectRoot
        $env:AGENT_CONSOLE_HOST = '127.0.0.1'
        $env:AGENT_CONSOLE_PORT = [string]$Port
        $env:AGENT_CONSOLE_OUTPUT_ROOT = $runsRoot
        $logRoot = Join-Path $projectRoot ('output\agent_console_service\launcher_' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
        $stderr = Join-Path $logRoot 'server.err.log'
        $server = Start-Process -FilePath $condaPath -ArgumentList @(
            'run', '--no-capture-output', '-n', 'txfp_dinov3', 'python', '-m', 'apps.agent_console.run'
        ) -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logRoot 'server.out.log') -RedirectStandardError $stderr -PassThru
        Write-Output "Starting Web Agent. Logs: $logRoot"
        $deadline = [DateTime]::UtcNow.AddSeconds(90)
        while (-not (Test-AgentReady)) {
            if ($server.HasExited) {
                throw "Server exited ($($server.ExitCode)). Check $stderr. Verify the txfp_dinov3 environment and install: pip install -e `".[agent]`"."
            }
            if ([DateTime]::UtcNow -gt $deadline) {
                throw "Server did not become ready within 90 seconds. Check $stderr."
            }
            Start-Sleep -Milliseconds 500
        }
    }
    Write-Output "Web Agent ready: $url"
    if (-not $NoBrowser) { Start-Process $url }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    if ($ShowErrors) {
        Add-Type -AssemblyName System.Windows.Forms
        [System.Windows.Forms.MessageBox]::Show($_.Exception.Message, 'Web Agent startup failed') | Out-Null
    }
    exit 1
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    if ($mutex) { $mutex.Dispose() }
}
