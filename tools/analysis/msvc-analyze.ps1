# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#static-analysis
# References: Microsoft documentation of cl /analyze, /analyze:external-, /analyze:ruleset,
#             /analyze:log and /analyze:log:format:sarif, /external:I and /external:W0; SARIF 2.1.0;
#             php-src win32/build/confutils.js (BSD-3-Clause, read only; the define list of a
#             phpize build)
#
# MSVC /analyze over the PHP binding (every src/php/**/*.c), which phpize cannot do because it
# disables the analyser. The core is analysed by the msvc-analyze CMake preset.
#
#   powershell -File tools\analysis\msvc-analyze.ps1 -Devel <devel pack> [-Out <dir>]
#              [-VcVars <vcvars64.bat | vcvarsall.bat>] [-VcVarsArgs <arguments>]
#              [-Ts nts|ts] [-ZendDebug 0|1]
#
#   -Devel      the PHP devel pack (the directory that holds include\main, include\Zend, ...)
#   -Out        where the SARIF logs go (default: out\msvc-analyze\php under the repository)
#   -VcVars     a vcvars64.bat or vcvarsall.bat whose environment is imported first; without it
#               cl must already be on PATH (a developer command prompt, or the CI step that sets
#               the environment up)
#   -VcVarsArgs arguments for the batch file (default for vcvarsall.bat: x64; for example
#               "x64 -vcvars_ver=14.41" selects a toolset)
#   -Ts         thread safety of the devel pack: nts (default) or ts (adds ZTS=1)
#   -ZendDebug  ZEND_DEBUG of the PHP the headers belong to: 0 (default, a release PHP, adds
#               NDEBUG) or 1 (a debug or ASan PHP)
#
# Steps:
#   1. Compile every src/php/**/*.c, one cl run per file, with /analyze, the rule set
#      tools\analysis\numpower.ruleset, SARIF logs and the PHP headers as external headers whose
#      analysis and warnings are switched off. The define list is the one a phpize build passes
#      (the devel pack's headers define none of these themselves); /sdl is not used, because it
#      turns warning C4146 of the PHP headers into an error. The NumPower analysis switches
#      ND_ANALYSIS=1 and ND_DEBUG=1 are those of the msvc-analyze preset; for PHP 8.4 headers the
#      define max_align_t=double of config.w32 is added.
#   2. Parse the SARIF logs and fail on any result.
#   3. Compile once more without /analyze:external- and print how many results that switch
#      suppressed (the "/analyze noise" of the PHP headers).
#
# Exit codes: 0 no result; 1 at least one result; 2 bad input or environment; 3 cl failed;
# 4 cl could not load the rule set or rejected a required option.
#
# Works in Windows PowerShell 5.1 and PowerShell 7. ASCII only.

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Devel,
    [string]$Out = '',
    [string]$VcVars = '',
    [string]$VcVarsArgs = '',
    [ValidateSet('nts', 'ts')][string]$Ts = 'nts',
    [ValidateSet(0, 1)][int]$ZendDebug = 0
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

function Write-Step([string]$Text) { Write-Host ('[msvc-analyze] ' + $Text) }

function Stop-Analyze([int]$Code, [string]$Message) {
    $ex = New-Object System.Exception $Message
    $ex.Data['code'] = $Code
    throw $ex
}

function Get-FullPath([string]$Path) {
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path).TrimEnd('\')
}

# Quote one argument for a Windows command line.
function ConvertTo-Arg([string]$Text) {
    if ($Text.Length -gt 0 -and $Text -notmatch '[\s"]') { return $Text }
    return '"' + ($Text -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

# Run a program without a shell and capture its output. Both streams are read to the end, so a
# chatty compiler cannot block on a full pipe.
function Invoke-Capture([string]$Exe, [string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = (($ArgList | ForEach-Object { ConvertTo-Arg $_ }) -join ' ')
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    $proc.WaitForExit()
    return [pscustomobject]@{ ExitCode = $proc.ExitCode; Output = ($outTask.Result + $errTask.Result) }
}

# Import the environment a vcvars batch file sets up into this process.
function Import-VcEnv([string]$Bat, [string]$BatArgs) {
    if (-not (Test-Path -LiteralPath $Bat -PathType Leaf)) { Stop-Analyze 2 ("-VcVars file not found: {0}" -f $Bat) }
    $leaf = [System.IO.Path]::GetFileName($Bat).ToLowerInvariant()
    if ($leaf -eq 'vcvarsall.bat' -and -not $BatArgs) { $BatArgs = 'x64' }
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ('nd-vcenv-' + [guid]::NewGuid().ToString('N') + '.cmd')
    $text = "@echo off`r`n" + ('call "{0}" {1} >nul 2>nul' -f $Bat, $BatArgs) + "`r`nif errorlevel 1 exit /b 13`r`nset`r`n"
    [System.IO.File]::WriteAllText($tmp, $text, [System.Text.Encoding]::ASCII)
    try {
        $r = Invoke-Capture 'cmd.exe' @('/d', '/c', $tmp)
    } finally {
        Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
    }
    if ($r.ExitCode -ne 0) { Stop-Analyze 2 ("the environment script {0} failed (exit code {1})" -f $Bat, $r.ExitCode) }
    $count = 0
    foreach ($line in ($r.Output -split "`r?`n")) {
        $i = $line.IndexOf('=')
        if ($i -gt 0 -and $line[0] -ne '=') {
            [System.Environment]::SetEnvironmentVariable($line.Substring(0, $i), $line.Substring($i + 1), 'Process')
            $count++
        }
    }
    if ($count -eq 0) { Stop-Analyze 2 ("the environment script {0} printed no variables" -f $Bat) }
}

# Number of results in the SARIF logs under $Dir, with one line per result.
function Get-SarifResults([string]$Dir) {
    $items = New-Object System.Collections.Generic.List[object]
    foreach ($f in @(Get-ChildItem -LiteralPath $Dir -Filter '*.sarif' -File)) {
        $doc = Get-Content -Raw -LiteralPath $f.FullName | ConvertFrom-Json
        foreach ($run in @($doc.runs)) {
            if ($null -eq $run -or $null -eq $run.PSObject.Properties['results']) { continue }
            $uris = @()
            if ($null -ne $run.PSObject.Properties['artifacts']) { $uris = @($run.artifacts | ForEach-Object { $_.location.uri }) }
            foreach ($res in @($run.results)) {
                $loc = $res.locations[0].physicalLocation
                $uri = ''
                $idx = $loc.artifactLocation.PSObject.Properties['index']
                if ($null -ne $idx -and $idx.Value -lt $uris.Count) { $uri = [string]$uris[$idx.Value] }
                $line = 0
                if ($null -ne $loc.PSObject.Properties['region']) { $line = $loc.region.startLine }
                $items.Add([pscustomobject]@{ Rule = [string]$res.ruleId; File = ($uri -replace '^file:///', ''); Line = $line; Message = [string]$res.message.text; Log = $f.Name })
            }
        }
    }
    return $items
}

function Invoke-Main {
    $repo = Get-FullPath (Join-Path $PSScriptRoot '..\..')
    $develFull = Get-FullPath $Devel
    $incRoot = Join-Path $develFull 'include'
    $incDirs = @($incRoot) + @('main', 'Zend', 'TSRM', 'ext' | ForEach-Object { Join-Path $incRoot $_ })
    foreach ($d in $incDirs) {
        if (-not (Test-Path -LiteralPath $d -PathType Container)) { Stop-Analyze 2 ("not a PHP devel pack, missing {0}" -f $d) }
    }
    $ruleset = Join-Path $PSScriptRoot 'numpower.ruleset'
    if (-not (Test-Path -LiteralPath $ruleset -PathType Leaf)) { Stop-Analyze 2 ("missing rule set {0}" -f $ruleset) }

    if (-not $Out) { $Out = Join-Path $repo 'out\msvc-analyze\php' }
    $outFull = Get-FullPath $Out
    if ($outFull.Length -le 3 -or $outFull -eq $repo -or $outFull -eq (Join-Path $repo 'src')) { Stop-Analyze 2 ("refusing to use {0} as the output directory" -f $outFull) }

    $sources = @(Get-ChildItem -LiteralPath (Join-Path $repo 'src\php') -Recurse -Filter '*.c' -File | Sort-Object FullName)
    if ($sources.Count -eq 0) { Stop-Analyze 2 'no C source under src\php' }

    if ($VcVars) { Import-VcEnv (Get-FullPath $VcVars) $VcVarsArgs }
    $cl = Get-Command 'cl.exe' -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $cl) { Stop-Analyze 2 'cl.exe is not on PATH: run from a developer command prompt or pass -VcVars' }
    $banner = Invoke-Capture $cl.Source @()
    $ver = ''
    if ($banner.Output -match '(\d+\.\d+\.\d+(\.\d+)?)\s+\S+\s+x64') { $ver = $Matches[1] }
    Write-Step ("cl {0} ({1})" -f $ver, $cl.Source)
    Write-Step ("devel pack {0}; Ts={1}; ZEND_DEBUG={2}; {3} source file(s)" -f $develFull, $Ts, $ZendDebug, $sources.Count)

    # The define list of a phpize build (docs/spec/build.md#warnings).
    $defs = @('ZEND_WIN32=1', 'PHP_WIN32=1', 'WIN32', '_WINDOWS', 'WINDOWS=1', '_MBCS', '_USE_MATH_DEFINES',
        'ENABLE_INTSAFE_SIGNED_FUNCTIONS', 'ZEND_ENABLE_STATIC_TSRMLS_CACHE=1', 'COMPILE_DL_NUMPOWER',
        'ZEND_COMPILE_DL_EXT=1', ('ZEND_DEBUG=' + $ZendDebug))
    if ($ZendDebug -eq 0) { $defs += 'NDEBUG' }
    if ($Ts -eq 'ts') { $defs += 'ZTS=1' }
    $defs += @('ND_ANALYSIS=1', 'ND_DEBUG=1')

    # PHP 8.4 headers typedef max_align_t, which the MSVC headers do not declare in C mode under
    # /std:c11; config.w32 passes the same workaround for cl (double has the alignment the
    # fallback branch builds). PHP 8.5 and later skip that branch on Windows.
    $verHeader = Join-Path $incRoot 'main\php_version.h'
    if (Test-Path -LiteralPath $verHeader -PathType Leaf) {
        $verText = [System.IO.File]::ReadAllText($verHeader)
        if ($verText -match '#define\s+PHP_MAJOR_VERSION\s+8\b' -and $verText -match '#define\s+PHP_MINOR_VERSION\s+4\b') {
            $defs += 'max_align_t=double'
        }
    }

    $tail = New-Object System.Collections.Generic.List[string]
    $tail.AddRange([string[]]@('/analyze:ruleset', $ruleset, '/analyze:log:format:sarif', '/std:c11', '/Zc:preprocessor', '/utf-8', '/external:W0'))
    foreach ($d in $incDirs) { $tail.AddRange([string[]]@('/external:I', $d)) }
    foreach ($d in $defs) { $tail.AddRange([string[]]@('/D', $d)) }

    New-Item -ItemType Directory -Path $outFull -Force | Out-Null
    $noiseDir = Join-Path $outFull 'noise'
    foreach ($dir in @($outFull, $noiseDir)) {
        if (Test-Path -LiteralPath $dir) {
            Get-ChildItem -LiteralPath $dir -File | Where-Object { $_.Extension -eq '.sarif' -or $_.Extension -eq '.obj' } | Remove-Item -Force
        }
    }
    New-Item -ItemType Directory -Path $noiseDir -Force | Out-Null

    $objDir = Join-Path $outFull 'obj'
    New-Item -ItemType Directory -Path $objDir -Force | Out-Null

    $srcRoot = (Join-Path $repo 'src\php').TrimEnd('\') + '\'
    $failures = New-Object System.Collections.Generic.List[string]
    foreach ($pass in @('gate', 'noise')) {
        $dir = $outFull
        if ($pass -eq 'noise') { $dir = $noiseDir }
        foreach ($s in $sources) {
            $rel = $s.FullName.Substring($srcRoot.Length)
            $name = ($rel -replace '[\\/]', '_') -replace '\.c$', ''
            $argv = New-Object System.Collections.Generic.List[string]
            $argv.AddRange([string[]]@('/nologo', '/c', '/analyze'))
            if ($pass -eq 'gate') { $argv.Add('/analyze:external-') }
            $argv.AddRange($tail)
            $argv.AddRange([string[]]@('/analyze:log', (Join-Path $dir ($name + '.sarif')), ('/Fo' + (Join-Path $objDir ($name + '.obj'))), $s.FullName))
            $r = Invoke-Capture $cl.Source $argv.ToArray()
            if ($r.Output -match '\bC6800\b') {
                Stop-Analyze 4 ("cl could not load the rule set {0} (warning C6800):`n{1}" -f $ruleset, $r.Output)
            }
            if ($r.Output -match '\bD9002\b') {
                Stop-Analyze 4 ("cl ignored an option it does not know (warning D9002; the option list is fixed):`n{0}" -f $r.Output)
            }
            if ($r.ExitCode -ne 0) {
                $failures.Add($rel)
                Write-Host $r.Output
            }
        }
        if ($failures.Count -gt 0) { Stop-Analyze 3 ("cl failed on: {0}" -f ($failures -join ', ')) }
    }

    $gate = @(Get-SarifResults $outFull)
    $noise = @(Get-SarifResults $noiseDir)
    $suppressed = [Math]::Max(0, $noise.Count - $gate.Count)

    foreach ($g in $gate) {
        Write-Host ("{0}: {1}:{2}: {3} [{4}]" -f $g.Rule, $g.File, $g.Line, $g.Message, $g.Log)
    }
    Write-Step ("results: {0}" -f $gate.Count)
    Write-Step ("results suppressed by /analyze:external-: {0} (without it: {1}; with it: {2})" -f $suppressed, $noise.Count, $gate.Count)
    if ($noise.Count -gt 0) {
        $byRule = $noise | Group-Object Rule | Sort-Object Count -Descending | ForEach-Object { '{0} x{1}' -f $_.Name, $_.Count }
        Write-Step ("without /analyze:external-: {0}" -f ($byRule -join ', '))
    }
    Write-Step ("SARIF logs in {0}" -f $outFull)
    if ($gate.Count -gt 0) { Stop-Analyze 1 ("{0} result(s)" -f $gate.Count) }
    Write-Step 'PASS: zero results'
}

try {
    Invoke-Main
    exit 0
} catch {
    $code = 2
    if ($_.Exception.Data.Contains('code')) { $code = [int]$_.Exception.Data['code'] }
    [Console]::Error.WriteLine('[msvc-analyze] ' + $_.Exception.Message)
    exit $code
}
