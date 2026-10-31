[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('simulate', 'test', 'reference')]
    [string]$Mode = 'simulate',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$localPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
$calibreRunner = 'C:/Program Files/Calibre2/calibre-debug.exe'
$bootstrap = Join-Path $projectRoot 'scripts/bootstrap.py'
$oldCalibreConfig = $env:CALIBRE_CONFIG_DIRECTORY
$oldMplConfig = $env:MPLCONFIGDIR
try {
    $env:CALIBRE_CONFIG_DIRECTORY = Join-Path $projectRoot '.tools/calibre-config'
    $env:MPLCONFIGDIR = Join-Path $projectRoot '.tools/mpl'
    $null = New-Item -ItemType Directory -Force $env:CALIBRE_CONFIG_DIRECTORY, $env:MPLCONFIGDIR
    $usablePython = $false
    if (Test-Path -LiteralPath $localPython) {
        try {
            & $localPython --version 2>$null | Out-Null
            $usablePython = $LASTEXITCODE -eq 0
        } catch { $usablePython = $false }
    }
    if ($usablePython) {
        & $localPython $bootstrap $Mode @CliArgs
    } elseif (Test-Path -LiteralPath $calibreRunner) {
        Write-Host 'Using Calibre embedded Python; dependencies from local .venv.'
        & $calibreRunner -e $bootstrap -- $Mode @CliArgs
    } else {
        throw 'Install Python 3.11+ and create .venv as described in README.md.'
    }
    if ($LASTEXITCODE -ne 0) { throw "Runner exited with code $LASTEXITCODE" }
} finally {
    $env:CALIBRE_CONFIG_DIRECTORY = $oldCalibreConfig
    $env:MPLCONFIGDIR = $oldMplConfig
}
