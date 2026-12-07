[CmdletBinding()]
param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$frontendRoot = Join-Path $repoRoot 'frontend'
$allowedEnvKeys = @('APP_HOST','APP_PORT','CORS_ORIGINS','MAX_UPLOAD_SIZE_MB','BANK_DIR','INSPECTRA_EXACT_KNN_ARTIFACT_DIR','MVTEC_PIPELINE_ARTIFACT_DIR','INSPECTRA_LOCALIZATION_METHOD','PATCHCORE_LOCALIZATION_ARTIFACT_DIR','PREDICTIONS_DIR','MONGODB_URI','MONGODB_DATABASE','MONGODB_COLLECTION','MONGODB_TIMEOUT_MS','INSPECTRA_PYTHON','INSPECTRA_FRONTEND_HOST','INSPECTRA_FRONTEND_PORT','INSPECTRA_ADMIN_TOKEN','INSPECTRA_ADMIN_ACCESS_MODE','INSPECTRA_DEPLOYMENT_MODE','INSPECTRA_ACCESS_ISSUER','INSPECTRA_ACCESS_AUDIENCE','INSPECTRA_ACCESS_OPERATOR_EMAILS','INSPECTRA_ACCESS_ADMIN_EMAILS','INSPECTRA_ALLOWED_BROWSER_ORIGINS','INSPECTRA_MAX_CONCURRENT_INFERENCE','INSPECTRA_MAX_IMAGE_PIXELS','INSPECTRA_TRAINING_MANAGEMENT_ENABLED','INSPECTRA_TRAINING_MANAGEMENT_ROOT','INSPECTRA_TRAINING_DINO_CACHE_DIR','INSPECTRA_TRAINING_NAMESPACE','INSPECTRA_TRAINING_DISPATCH_POLL_MS','INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST')
$backendOnlyEnvKeys = @('INSPECTRA_ADMIN_TOKEN','INSPECTRA_ADMIN_ACCESS_MODE','INSPECTRA_DEPLOYMENT_MODE','INSPECTRA_ACCESS_ISSUER','INSPECTRA_ACCESS_AUDIENCE','INSPECTRA_ACCESS_OPERATOR_EMAILS','INSPECTRA_ACCESS_ADMIN_EMAILS','INSPECTRA_ALLOWED_BROWSER_ORIGINS','INSPECTRA_MAX_CONCURRENT_INFERENCE','INSPECTRA_MAX_IMAGE_PIXELS','INSPECTRA_TRAINING_MANAGEMENT_ENABLED','INSPECTRA_TRAINING_MANAGEMENT_ROOT','INSPECTRA_TRAINING_DINO_CACHE_DIR','INSPECTRA_TRAINING_NAMESPACE','INSPECTRA_TRAINING_DISPATCH_POLL_MS','INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST')

function Import-SafeEnvFile { param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return }
    $lineNumber=0; $processEnv=[Environment]::GetEnvironmentVariables('Process'); $seenKeys=[System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach($line in Get-Content -LiteralPath $Path) {
        $lineNumber++; $trimmed=$line.Trim()
        if(-not $trimmed -or $trimmed.StartsWith('#')) { continue }
        if($trimmed -notmatch '^([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$') { throw "Invalid .env syntax at line $lineNumber; shell commands are not supported." }
        $name=$Matches[1]
        if($name -notin $allowedEnvKeys) { throw "Unsupported .env key '$name' at line $lineNumber." }
        if(-not $seenKeys.Add($name)) { throw "Duplicate .env key '$name' at line $lineNumber." }
        if($backendOnlyEnvKeys -contains $name) { continue }
        if(($name -eq 'INSPECTRA_EXACT_KNN_ARTIFACT_DIR' -and $processEnv.Contains('MVTEC_PIPELINE_ARTIFACT_DIR')) -or ($name -eq 'MVTEC_PIPELINE_ARTIFACT_DIR' -and $processEnv.Contains('INSPECTRA_EXACT_KNN_ARTIFACT_DIR'))) { continue }
        if($processEnv.Contains($name)) { continue }
        $value=$Matches[2].Trim()
        if($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'")))) { $value=$value.Substring(1,$value.Length-2) }
        elseif($value.StartsWith('"') -or $value.StartsWith("'") -or $value.EndsWith('"') -or $value.EndsWith("'")) { throw "Unbalanced .env quote at line $lineNumber." }
        [Environment]::SetEnvironmentVariable($name,$value,'Process')
    }
}
function Find-CommandPath { param([string]$Name)
    if(Test-Path -LiteralPath $Name -PathType Leaf) { return (Resolve-Path -LiteralPath $Name).Path }
    $found=Get-Command $Name -ErrorAction SilentlyContinue | Where-Object CommandType -eq 'Application' | Select-Object -First 1
    if($found) { return $found.Source }; return $null
}
function Test-PythonCandidate { param([string]$Executable,[string[]]$PrefixArgs=@())
    try { & $Executable @PrefixArgs -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,13) else 1)' 2>$null; if($LASTEXITCODE -eq 0) { $version=& $Executable @PrefixArgs --version; $versionText=(($version | Select-Object -Last 1) -replace '^Python\s+',''); return [pscustomobject]@{Executable=$Executable;PrefixArgs=$PrefixArgs;Version=$versionText} } } catch { }
    return $null
}

try {
    $processEnv=[Environment]::GetEnvironmentVariables('Process'); $envPath=[Environment]::GetEnvironmentVariable('INSPECTRA_ENV_FILE','Process'); $explicitEnvFile=$processEnv.Contains('INSPECTRA_ENV_FILE')
    if($explicitEnvFile -and -not $envPath) { throw 'INSPECTRA_ENV_FILE is explicitly set but empty.' }
    if(-not $explicitEnvFile) { $envPath=Join-Path $repoRoot '.env' } elseif(-not [IO.Path]::IsPathRooted($envPath)) { $envPath=Join-Path $repoRoot $envPath }
    if($explicitEnvFile -and -not (Test-Path -LiteralPath $envPath -PathType Leaf)) { throw 'The explicitly selected environment file is missing or unreadable.' }
    Import-SafeEnvFile $envPath
    $python=$null; $pythonOverride=[Environment]::GetEnvironmentVariable('INSPECTRA_PYTHON','Process')
    if($pythonOverride) { $path=Find-CommandPath $pythonOverride; if(-not $path) { throw 'INSPECTRA_PYTHON does not resolve to an executable.' }; $python=Test-PythonCandidate $path; if(-not $python) { throw 'INSPECTRA_PYTHON must be Python 3.13 or newer.' } }
    else {
        $candidates=@(); $venv=[Environment]::GetEnvironmentVariable('VIRTUAL_ENV','Process')
        if($venv) { $candidates += Join-Path $venv 'Scripts/python.exe' }; $candidates += Join-Path $repoRoot '.venv/Scripts/python.exe'
        $py=Find-CommandPath 'py'; if($py) { $candidates += [pscustomobject]@{Executable=$py;PrefixArgs=@('-3.13')} }
        foreach($name in @('python3.13','python3','python')) { $resolved=Find-CommandPath $name; if($resolved) { $candidates += $resolved } }
        foreach($candidate in $candidates) {
            if($candidate -is [string]) { if(-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }; $found=Test-PythonCandidate $candidate }
            else { $found=Test-PythonCandidate $candidate.Executable $candidate.PrefixArgs }
            if($found) { $python=$found; break }
        }
        if(-not $python) { throw 'Python 3.13+ was not found. Activate a compatible environment or set INSPECTRA_PYTHON.' }
    }
    if(-not (Test-Path -LiteralPath (Join-Path $frontendRoot 'index.html') -PathType Leaf)) { throw "Frontend entry is missing under $frontendRoot." }
    $vars=[Environment]::GetEnvironmentVariables('Process')
    $hostSetting=[Environment]::GetEnvironmentVariable('INSPECTRA_FRONTEND_HOST','Process')
    if($vars.Contains('INSPECTRA_FRONTEND_HOST') -and -not $hostSetting) { throw 'INSPECTRA_FRONTEND_HOST is set but empty.' }; if(-not $hostSetting) { $hostSetting='localhost' }
    $portSetting=[Environment]::GetEnvironmentVariable('INSPECTRA_FRONTEND_PORT','Process')
    if($vars.Contains('INSPECTRA_FRONTEND_PORT') -and -not $portSetting) { throw 'INSPECTRA_FRONTEND_PORT is set but empty.' }; if(-not $portSetting) { $portSetting='5173' }
    $port=0; if(-not [int]::TryParse($portSetting,[ref]$port) -or $port -lt 1 -or $port -gt 65535) { throw 'INSPECTRA_FRONTEND_PORT must be an integer from 1 to 65535.' }
    $versionArgs=@(); if($python.PrefixArgs) { $versionArgs += $python.PrefixArgs }; $versionArgs += '--version'
    $version=& $python.Executable @versionArgs; if($LASTEXITCODE -ne 0) { throw 'Could not query Python version.' }; $versionText=(($version | Select-Object -Last 1) -replace '^Python\s+','')
    Write-Output "Frontend startup configuration: Python $versionText; host=$hostSetting; port=$port; root=$frontendRoot"
    if($CheckOnly) { exit 0 }
    Push-Location -LiteralPath $repoRoot
    try { $serverArgs=@(); if($python.PrefixArgs) { $serverArgs += $python.PrefixArgs }; $serverArgs += @('-m','http.server',"$port",'--bind',$hostSetting,'--directory',$frontendRoot); & $python.Executable @serverArgs; exit $LASTEXITCODE }
    finally { Pop-Location }
} catch { [Console]::Error.WriteLine("Frontend startup failed: $($_.Exception.Message)"); exit 1 }
