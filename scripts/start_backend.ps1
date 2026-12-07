[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$FullVerify
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$srcPath = Join-Path $repoRoot 'src'
$candidateDefault = Join-Path $repoRoot 'artifacts/production/mvtec_ad_candidate_20261126T153603Z'
$allowedEnvKeys = @(
    'APP_HOST', 'APP_PORT', 'CORS_ORIGINS', 'MAX_UPLOAD_SIZE_MB', 'BANK_DIR',
    'INSPECTRA_EXACT_KNN_ARTIFACT_DIR', 'MVTEC_PIPELINE_ARTIFACT_DIR', 'INSPECTRA_LOCALIZATION_METHOD',
    'PATCHCORE_LOCALIZATION_ARTIFACT_DIR', 'PREDICTIONS_DIR', 'MONGODB_URI',
    'MONGODB_DATABASE', 'MONGODB_COLLECTION', 'MONGODB_TIMEOUT_MS',
    'INSPECTRA_PYTHON', 'INSPECTRA_FRONTEND_HOST', 'INSPECTRA_FRONTEND_PORT',
    'INSPECTRA_ADMIN_TOKEN', 'INSPECTRA_ADMIN_ACCESS_MODE', 'INSPECTRA_DEPLOYMENT_MODE',
    'INSPECTRA_ACCESS_ISSUER', 'INSPECTRA_ACCESS_AUDIENCE', 'INSPECTRA_ACCESS_OPERATOR_EMAILS',
    'INSPECTRA_ACCESS_ADMIN_EMAILS', 'INSPECTRA_ALLOWED_BROWSER_ORIGINS',
    'INSPECTRA_MAX_CONCURRENT_INFERENCE', 'INSPECTRA_MAX_IMAGE_PIXELS', 'INSPECTRA_TRAINING_MANAGEMENT_ENABLED',
    'INSPECTRA_TRAINING_MANAGEMENT_ROOT', 'INSPECTRA_TRAINING_DINO_CACHE_DIR',
    'INSPECTRA_TRAINING_NAMESPACE', 'INSPECTRA_TRAINING_DISPATCH_POLL_MS',
    'INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST'
)

function Import-SafeEnvFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return }
    $lineNumber = 0
    $seenKeys = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $processEnv = [Environment]::GetEnvironmentVariables('Process')
    foreach ($line in Get-Content -LiteralPath $Path) {
        $lineNumber++
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith('#')) { continue }
        if ($trimmed -notmatch '^([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$') {
            throw "Invalid .env syntax at line $lineNumber. Use KEY=value; shell commands are not supported."
        }
        $name = $Matches[1]
        if ($name -notin $allowedEnvKeys) { throw "Unsupported .env key '$name' at line $lineNumber." }
        if (-not $seenKeys.Add($name)) { throw "Duplicate .env key '$name' at line $lineNumber." }
        if (($name -eq 'INSPECTRA_EXACT_KNN_ARTIFACT_DIR' -and $processEnv.Contains('MVTEC_PIPELINE_ARTIFACT_DIR')) -or
            ($name -eq 'MVTEC_PIPELINE_ARTIFACT_DIR' -and $processEnv.Contains('INSPECTRA_EXACT_KNN_ARTIFACT_DIR'))) { continue }
        if ($processEnv.Contains($name)) { continue }
        $value = $Matches[2].Trim()
        if ($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'")))) {
            $value = $value.Substring(1, $value.Length - 2)
        } elseif ($value.StartsWith('"') -or $value.StartsWith("'") -or $value.EndsWith('"') -or $value.EndsWith("'")) {
            throw "Unbalanced quote in .env value at line $lineNumber."
        }
        [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    }
}

function Find-CommandPath {
    param([string]$Name)
    if (Test-Path -LiteralPath $Name -PathType Leaf) { return (Resolve-Path -LiteralPath $Name).Path }
    $found = Get-Command $Name -ErrorAction SilentlyContinue | Where-Object CommandType -eq 'Application' | Select-Object -First 1
    if ($found) { return $found.Source }
    return $null
}

function Test-PythonCandidate {
    param([string]$Executable, [string[]]$PrefixArgs = @())
    try {
        & $Executable @PrefixArgs -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)' 2>$null
        if ($LASTEXITCODE -eq 0) { $version = & $Executable @PrefixArgs --version; $versionText=(($version | Select-Object -Last 1) -replace '^Python\s+',''); return [pscustomobject]@{ Executable=$Executable; PrefixArgs=$PrefixArgs; Version=$versionText } }
    } catch { }
    return $null
}

try {
    $processEnv = [Environment]::GetEnvironmentVariables('Process')
    $envPath = [Environment]::GetEnvironmentVariable('INSPECTRA_ENV_FILE', 'Process')
    $explicitEnvFile = $processEnv.Contains('INSPECTRA_ENV_FILE')
    if ($explicitEnvFile -and -not $envPath) { throw 'INSPECTRA_ENV_FILE is explicitly set but empty.' }
    if (-not $explicitEnvFile) { $envPath = Join-Path $repoRoot '.env' }
    elseif (-not [IO.Path]::IsPathRooted($envPath)) { $envPath = Join-Path $repoRoot $envPath }
    if ($explicitEnvFile -and -not (Test-Path -LiteralPath $envPath -PathType Leaf)) { throw 'The explicitly selected environment file is missing or unreadable.' }
    if (-not [IO.Path]::IsPathRooted($envPath)) { $envPath = Join-Path $repoRoot $envPath }
    Import-SafeEnvFile -Path $envPath

    $python = $null
    $pythonOverride = [Environment]::GetEnvironmentVariable('INSPECTRA_PYTHON', 'Process')
    if ($pythonOverride) {
        $path = Find-CommandPath $pythonOverride
        if (-not $path) { throw 'INSPECTRA_PYTHON does not resolve to an executable.' }
        $python = Test-PythonCandidate $path
        if (-not $python) { throw 'INSPECTRA_PYTHON must be Python 3.13 or newer.' }
    } else {
        $candidates = @()
        $venv = [Environment]::GetEnvironmentVariable('VIRTUAL_ENV', 'Process')
        if ($venv) { $candidates += (Join-Path $venv 'Scripts/python.exe') }
        $candidates += (Join-Path $repoRoot '.venv/Scripts/python.exe')
        $pyLauncher = Find-CommandPath 'py'
        if ($pyLauncher) { $candidates += [pscustomobject]@{ Executable=$pyLauncher; PrefixArgs=@('-3.13') } }
        foreach ($name in @('python3.13', 'python3', 'python')) {
            $resolved = Find-CommandPath $name
            if ($resolved) { $candidates += $resolved }
        }
        foreach ($candidate in $candidates) {
            if ($candidate -is [string]) {
                if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
                $foundPython = Test-PythonCandidate $candidate
            } else {
                $foundPython = Test-PythonCandidate $candidate.Executable $candidate.PrefixArgs
            }
            if ($foundPython) { $python = $foundPython; break }
        }
        if (-not $python) { throw 'Python 3.13+ was not found. Activate a compatible environment or set INSPECTRA_PYTHON to its executable.' }
    }

    $env:PYTHONDONTWRITEBYTECODE = '1'
    if ($env:PYTHONPATH) { $env:PYTHONPATH = "$srcPath$([IO.Path]::PathSeparator)$env:PYTHONPATH" }
    else { $env:PYTHONPATH = $srcPath }
    if (-not [Environment]::GetEnvironmentVariables('Process').Contains('APP_HOST')) { $env:APP_HOST = 'localhost' }
    if (-not [Environment]::GetEnvironmentVariables('Process').Contains('APP_PORT')) { $env:APP_PORT = '8000' }
    if ($env:APP_HOST -notmatch '\S') { throw 'APP_HOST cannot be empty.' }
    $port = 0
    if (-not [int]::TryParse($env:APP_PORT, [ref]$port) -or $port -lt 1 -or $port -gt 65535) { throw 'APP_PORT must be an integer from 1 to 65535.' }

    $configuredEnvironment = [Environment]::GetEnvironmentVariables('Process')
    $canonicalArtifact = [Environment]::GetEnvironmentVariable('INSPECTRA_EXACT_KNN_ARTIFACT_DIR', 'Process')
    $legacyArtifact = [Environment]::GetEnvironmentVariable('MVTEC_PIPELINE_ARTIFACT_DIR', 'Process')
    $canonicalSet = $configuredEnvironment.Contains('INSPECTRA_EXACT_KNN_ARTIFACT_DIR')
    $legacySet = $configuredEnvironment.Contains('MVTEC_PIPELINE_ARTIFACT_DIR')
    if ($canonicalSet -and -not $canonicalArtifact) { throw 'INSPECTRA_EXACT_KNN_ARTIFACT_DIR is set but empty.' }
    if ($legacySet -and -not $legacyArtifact) { throw 'MVTEC_PIPELINE_ARTIFACT_DIR is set but empty.' }
    if ($canonicalSet -and $legacySet -and $canonicalArtifact -ne $legacyArtifact) { throw 'INSPECTRA_EXACT_KNN_ARTIFACT_DIR conflicts with MVTEC_PIPELINE_ARTIFACT_DIR.' }
    if ($canonicalSet) { $artifactSetting = $canonicalArtifact }
    elseif ($legacySet) { $artifactSetting = $legacyArtifact }
    else { $artifactSetting = $candidateDefault }
    if (-not [IO.Path]::IsPathRooted($artifactSetting)) { $artifactSetting = Join-Path $repoRoot $artifactSetting }
    $artifactSetting = [IO.Path]::GetFullPath($artifactSetting)
    $env:INSPECTRA_EXACT_KNN_ARTIFACT_DIR = $artifactSetting
    $env:MVTEC_PIPELINE_ARTIFACT_DIR = $artifactSetting

    $localizationMethod = [Environment]::GetEnvironmentVariable('INSPECTRA_LOCALIZATION_METHOD', 'Process')
    if ($configuredEnvironment.Contains('INSPECTRA_LOCALIZATION_METHOD') -and -not $localizationMethod) {
        throw 'INSPECTRA_LOCALIZATION_METHOD is set but empty.'
    }
    if (-not $localizationMethod) { $localizationMethod = 'disabled' }
    $localizationMethod = $localizationMethod.Trim().ToLowerInvariant()
    if ($localizationMethod -notin @('disabled', 'raw_patchcore')) {
        throw "INSPECTRA_LOCALIZATION_METHOD must be 'disabled' or 'raw_patchcore'."
    }
    $env:INSPECTRA_LOCALIZATION_METHOD = $localizationMethod

    $patchcoreSetting = [Environment]::GetEnvironmentVariable('PATCHCORE_LOCALIZATION_ARTIFACT_DIR', 'Process')
    if ($configuredEnvironment.Contains('PATCHCORE_LOCALIZATION_ARTIFACT_DIR') -and -not $patchcoreSetting) {
        throw 'PATCHCORE_LOCALIZATION_ARTIFACT_DIR is set but empty.'
    }
    if ($patchcoreSetting -and -not [IO.Path]::IsPathRooted($patchcoreSetting)) {
        $patchcoreSetting = Join-Path $repoRoot $patchcoreSetting
    }
    if ($patchcoreSetting) { $patchcoreSetting = [IO.Path]::GetFullPath($patchcoreSetting) }
    if (-not $patchcoreSetting) { $patchcoreSetting = Join-Path $repoRoot 'artifacts/production/patchcore_localization' }
    $env:PATCHCORE_LOCALIZATION_ARTIFACT_DIR = $patchcoreSetting

    $verifier = Join-Path $repoRoot 'scripts/verify_production_artifacts.py'
    $verifyArgs = @($verifier, '--artifact-dir', $artifactSetting, '--preflight', '--check-dinov2-cache')
    if ($FullVerify) { $verifyArgs = @($verifier, '--artifact-dir', $artifactSetting, '--full', '--check-dinov2-cache') }
    Push-Location -LiteralPath $repoRoot
    try {
        $invokeArgs = @()
        if ($python.PrefixArgs) { $invokeArgs += $python.PrefixArgs }
        $configArgs = @($invokeArgs) + @('-m', 'backend.config')
        & $python.Executable @configArgs
        if ($LASTEXITCODE -ne 0) { throw 'Backend configuration validation failed.' }
        $invokeArgs = @()
        if ($python.PrefixArgs) { $invokeArgs += $python.PrefixArgs }
        $invokeArgs += $verifyArgs
        & $python.Executable @invokeArgs
        if ($LASTEXITCODE -ne 0) { throw 'Artifact/model-cache preflight failed. Review the verifier output; no fallback was attempted.' }
        Write-Output "Backend startup configuration: Python $($python.Version); host=$env:APP_HOST; port=$port; Exact-kNN artifact directory=$artifactSetting; localization=$localizationMethod"
        if ($localizationMethod -eq 'raw_patchcore') { Write-Output 'Raw PatchCore readiness is independent from core readiness; an absent or invalid bundle leaves Exact-kNN usable and localization degraded.' }
        if (-not $FullVerify) { Write-Output 'Artifact preflight checked manifest structure, listed file sizes and local model-cache presence; it did not hash the 2.63 GiB payload.' }
        if ($CheckOnly) { exit 0 }
        $serverArgs = @()
        if ($python.PrefixArgs) { $serverArgs += $python.PrefixArgs }
        $serverArgs += @('-m', 'uvicorn', 'backend.main:app', '--host', $env:APP_HOST, '--port', "$port")
        & $python.Executable @serverArgs
        exit $LASTEXITCODE
    } finally {
        Pop-Location
    }
} catch {
    [Console]::Error.WriteLine("Backend startup failed: $($_.Exception.Message)")
    exit 1
}
