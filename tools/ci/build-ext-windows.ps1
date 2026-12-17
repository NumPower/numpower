# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: none
# References: php-sdk-binary-tools documentation (public); PHP extension build on Windows (phpize/configure/nmake, public)
#
# Build the extension against a PHP devel pack inside a PHP SDK shell, prove that
# the linker version is acceptable to the target PHP core, and prove that the DLL
# loads. Used for the Windows jobs that php-windows-builder does not cover (debug
# PHP, ASan PHP, clang-cl) and for local builds.
#
# Only config.w32 and src\** of the repository are copied (into <OutDir>\src); the
# repository itself is never written. One JSON object is printed at the end.
# Exit codes: 0 ok; 2 bad input; 9..13 build task (10 phpize, 11 configure,
# 12 nmake, 13 compiler environment not usable); 20 linker rejected by the core;
# 21 load check failed; 22 DLL not found.
#
# Works in Windows PowerShell 5.1 and PowerShell 7. ASCII only.

[CmdletBinding()]
param(
    # Repository root; default is found from this script's location.
    [string]$Repo = '',
    [Parameter(Mandatory = $true)][string]$Devel,
    [Parameter(Mandatory = $true)][string]$Php,
    [Parameter(Mandatory = $true)][string]$Sdk,
    # Must be outside -Repo and must not contain spaces (the SDK starter cannot quote its task path).
    [Parameter(Mandatory = $true)][string]$OutDir,
    [ValidateSet('msvc', 'clang')][string]$Toolset = 'msvc',
    [string]$LlvmBin = '',
    # 14.29 | 14.41 | 14.50; default is chosen from the devel pack's PHP_COMPILER_ID.
    [string]$VcVars = '',
    # The extension's config.w32 owns every compiler define (this script adds none).
    [string]$ConfigureArgs = '--enable-numpower=shared --enable-numpower-dev',
    # After configure, switch the generated Makefile from ZEND_DEBUG=0/NDEBUG to ZEND_DEBUG=1.
    [switch]$MakefileZendDebug,
    # Put the active MSVC bin\Hostx64\x64 (ASan runtime) on PATH for the load check.
    [switch]$AsanRuntimeOnPath
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$script:Timing = [ordered]@{ copy = 0; build = 0; linker_check = 0; load_check = 0 }
$script:Info = [ordered]@{}

function Write-Step([string]$Text) { Write-Host ('[build-ext] ' + $Text) }

function Stop-Build([int]$Code, [string]$Message) {
    $ex = New-Object System.Exception $Message
    $ex.Data['code'] = $Code
    throw $ex
}

function Get-FullPath([string]$Path) {
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path).TrimEnd('\')
}

function Test-IsUnder([string]$Path, [string]$Parent) {
    $p = ($Path.TrimEnd('\') + '\')
    $q = ($Parent.TrimEnd('\') + '\')
    return $p.StartsWith($q, [System.StringComparison]::OrdinalIgnoreCase)
}

# Paths end up in generated batch files: keep them printable ASCII without batch metacharacters.
function Assert-BatchSafe([string]$Name, [string]$Value, [bool]$AllowSpaces) {
    $pattern = '^[A-Za-z0-9_:\\/.\-]+$'
    if ($AllowSpaces) { $pattern = '^[A-Za-z0-9_:\\/.\-() ]+$' }
    if ($Value -notmatch $pattern) {
        Stop-Build 2 ("{0} '{1}' contains characters that are unsafe in a batch file (use plain ASCII letters, digits and _ : \ / . -{2})" -f $Name, $Value, $(if ($AllowSpaces) { ' ( ) and space' } else { '; no spaces' }))
    }
}

# Linker version stored in the PE optional header (the fields PHP's own loader reads).
function Get-LinkerVersion([string]$Path) {
    $fs = [System.IO.File]::OpenRead($Path)
    try {
        $buf = New-Object byte[] 4096
        $n = $fs.Read($buf, 0, $buf.Length)
        if ($n -lt 128 -or $buf[0] -ne 0x4D -or $buf[1] -ne 0x5A) { throw ("{0} is not a PE file" -f $Path) }
        $pe = [BitConverter]::ToInt32($buf, 0x3C)
        if ($pe -lt 64 -or ($pe + 28) -gt $n) { throw ("{0}: PE header out of range" -f $Path) }
        if ($buf[$pe] -ne 0x50 -or $buf[$pe + 1] -ne 0x45) { throw ("{0}: bad PE signature" -f $Path) }
        $major = [int]$buf[$pe + 26]
        $minor = [int]$buf[$pe + 27]
        return [pscustomobject]@{ Major = $major; Minor = $minor; Text = ('{0}.{1}' -f $major, $minor) }
    } finally {
        $fs.Dispose()
    }
}

# The core refuses an extension whose linker major differs, or (major 14) whose minor/10 band is newer.
function Test-LinkerAccepted($Ext, $Core) {
    if ($Ext.Major -ne $Core.Major) { return $false }
    if ($Core.Major -eq 14) {
        return ([math]::Floor($Ext.Minor / 10) -le [math]::Floor($Core.Minor / 10))
    }
    return $true
}

function Invoke-Capture([string]$Exe, [string[]]$ArgList) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $Exe @ArgList 2>&1 | ForEach-Object { "$_" }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    return [pscustomobject]@{ ExitCode = $code; Output = (@($out) -join "`n") }
}

function Get-VsWhere([string]$SdkDir) {
    $p = Join-Path $SdkDir 'bin\vswhere.exe'
    if (Test-Path -LiteralPath $p) { return $p }
    $pf = ${env:ProgramFiles(x86)}
    if ($pf) {
        $p = Join-Path $pf 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}

function Test-HasToolset([string]$VsPath, [string]$Ver) {
    if (-not $VsPath) { return $false }
    $d = Join-Path $VsPath 'VC\Tools\MSVC'
    if (-not (Test-Path -LiteralPath $d)) { return $false }
    return (@(Get-ChildItem -LiteralPath $d -Directory -Filter ($Ver + '.*')).Count -gt 0)
}

function Write-BatchFile([string]$Path, [string[]]$Lines) {
    $text = (($Lines -join "`r`n") + "`r`n")
    [System.IO.File]::WriteAllText($Path, $text, [System.Text.Encoding]::ASCII)
}

function Read-VcEnv([string]$Path) {
    $h = @{}
    if (Test-Path -LiteralPath $Path) {
        foreach ($line in [System.IO.File]::ReadAllLines($Path)) {
            $i = $line.IndexOf('=')
            if ($i -gt 0) { $h[$line.Substring(0, $i)] = $line.Substring($i + 1) }
        }
    }
    return $h
}

function Invoke-Build {
    # ---- inputs
    if (-not $Repo) { $Repo = Join-Path $PSScriptRoot '..\..' }
    $repoFull = Get-FullPath $Repo
    $develFull = Get-FullPath $Devel
    $phpFull = Get-FullPath $Php
    $sdkFull = Get-FullPath $Sdk
    $outFull = Get-FullPath $OutDir
    $script:Info['toolset'] = $Toolset
    $script:Info['configure_args'] = $ConfigureArgs

    if (-not (Test-Path -LiteralPath (Join-Path $repoFull 'config.w32'))) { Stop-Build 2 ("{0} has no config.w32" -f $repoFull) }
    if (-not (Test-Path -LiteralPath (Join-Path $repoFull 'src') -PathType Container)) { Stop-Build 2 ("{0} has no src directory" -f $repoFull) }
    if ($outFull.Length -le 3) { Stop-Build 2 '-OutDir must not be a drive root' }
    if ((Test-IsUnder $outFull $repoFull)) { Stop-Build 2 ("-OutDir {0} must be outside -Repo {1}" -f $outFull, $repoFull) }
    if ((Test-IsUnder $repoFull (Join-Path $outFull 'src'))) { Stop-Build 2 ("-Repo {0} lies inside {1}, which is wiped on every build" -f $repoFull, (Join-Path $outFull 'src')) }
    Assert-BatchSafe '-OutDir' $outFull $false
    Assert-BatchSafe '-Devel' $develFull $true
    Assert-BatchSafe '-Php' $phpFull $true
    Assert-BatchSafe '-Sdk' $sdkFull $true
    if ($ConfigureArgs -match '[&|<>^%"]') { Stop-Build 2 '-ConfigureArgs contains a batch metacharacter (& | < > ^ % ")' }

    $phpExe = Join-Path $phpFull 'php.exe'
    if (-not (Test-Path -LiteralPath $phpExe)) { Stop-Build 2 ("no php.exe in {0}" -f $phpFull) }
    if (-not (Test-Path -LiteralPath (Join-Path $develFull 'phpize.bat'))) { Stop-Build 2 ("no phpize.bat in {0}" -f $develFull) }
    if (-not (Test-Path -LiteralPath (Join-Path $sdkFull 'phpsdk-vs17-x64.bat'))) { Stop-Build 2 ("{0} is not a php-sdk-binary-tools directory" -f $sdkFull) }

    $llvmFull = ''
    if ($Toolset -eq 'clang') {
        if (-not $LlvmBin) { Stop-Build 2 '-Toolset clang needs -LlvmBin' }
        $llvmFull = Get-FullPath $LlvmBin
        Assert-BatchSafe '-LlvmBin' $llvmFull $true
        if (-not (Test-Path -LiteralPath (Join-Path $llvmFull 'clang-cl.exe'))) { Stop-Build 2 ("no clang-cl.exe in {0}" -f $llvmFull) }
    }

    # ---- which shell: from -VcVars, else from the devel pack's compiler id
    $wantVer = ''
    $starter = ''
    if ($VcVars) {
        if (@('14.29', '14.41', '14.50') -notcontains $VcVars) { Stop-Build 2 ("-VcVars must be 14.29, 14.41 or 14.50 (got '{0}')" -f $VcVars) }
        $wantVer = $VcVars
        if ($VcVars -eq '14.50') { $starter = 'phpsdk-vs18-x64.bat' } else { $starter = 'phpsdk-vs17-x64.bat' }
    } else {
        $hdr = Join-Path $develFull 'include\main\config.w32.h'
        if (-not (Test-Path -LiteralPath $hdr)) { Stop-Build 2 ("no config.w32.h in the devel pack: {0}" -f $hdr) }
        $m = [regex]::Match([System.IO.File]::ReadAllText($hdr), '#define\s+PHP_COMPILER_ID\s+"([^"]+)"')
        if (-not $m.Success) { Stop-Build 2 'PHP_COMPILER_ID not found in config.w32.h' }
        $cid = $m.Groups[1].Value
        $script:Info['compiler_id'] = $cid
        switch ($cid) {
            'VS16' { $starter = 'phpsdk-vs17-x64.bat'; $wantVer = '14.29' }
            'VS17' { $starter = 'phpsdk-vs17-x64.bat' }
            'VS18' { $starter = 'phpsdk-vs18-x64.bat' }
            default { Stop-Build 2 ("unsupported PHP_COMPILER_ID '{0}' in the devel pack" -f $cid) }
        }
    }
    $starterPath = Join-Path $sdkFull $starter
    if (-not (Test-Path -LiteralPath $starterPath)) { Stop-Build 2 ("missing {0}" -f $starterPath) }

    # The starter's -s option asks vswhere for the LATEST Visual Studio; on a machine with a newer
    # VS next to VS 2022 that instance lacks the older toolset. Detect it and use the instance that
    # has the toolset, calling vcvarsall directly (same environment the starter would build).
    $shellMode = 'sdk-starter'
    $vsPath = ''
    if ($wantVer) {
        $vswhere = Get-VsWhere $sdkFull
        if (-not $vswhere) { Stop-Build 2 'vswhere.exe not found (needed to locate the toolset)' }
        $latest = @(& $vswhere -nologo -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)[0]
        if (Test-HasToolset $latest $wantVer) {
            $shellMode = 'sdk-starter'
        } else {
            $all = @(& $vswhere -nologo -all -prerelease -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
            foreach ($cand in $all) { if ((-not $vsPath) -and (Test-HasToolset $cand $wantVer)) { $vsPath = $cand } }
            if (-not $vsPath) { Stop-Build 2 ("MSVC toolset {0} is not installed in any Visual Studio instance" -f $wantVer) }
            $shellMode = 'vcvarsall'
        }
    }
    $script:Info['vcvars_wanted'] = $wantVer
    $script:Info['shell'] = $shellMode
    Write-Step ("shell: {0} {1}{2}" -f $starter, $shellMode, $(if ($wantVer) { ' (toolset ' + $wantVer + ')' } else { '' }))

    # ---- 1. fresh copy of config.w32 and src\** only
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    New-Item -ItemType Directory -Path $outFull -Force | Out-Null
    $srcDir = Join-Path $outFull 'src'
    foreach ($stale in @($srcDir, (Join-Path $outFull 'build.log'), (Join-Path $outFull 'vcenv.txt'))) {
        if (Test-Path -LiteralPath $stale) { Remove-Item -LiteralPath $stale -Recurse -Force }
    }
    New-Item -ItemType Directory -Path $srcDir -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $repoFull 'config.w32') -Destination $srcDir
    Copy-Item -LiteralPath (Join-Path $repoFull 'src') -Destination $srcDir -Recurse
    $script:Timing['copy'] = [int]$sw.ElapsedMilliseconds

    # ---- 2. task.bat (runs inside the SDK shell) and run.bat (enters the shell)
    $log = Join-Path $outFull 'build.log'
    $vcenv = Join-Path $outFull 'vcenv.txt'
    $task = New-Object System.Collections.Generic.List[string]
    $task.Add('@echo off')
    $task.Add('rem Generated by build-ext-windows.ps1')
    if ($llvmFull) { $task.Add(('set "PATH={0};%PATH%"' -f $llvmFull)) }
    $task.Add(('set VCTools > "{0}" 2>nul' -f $vcenv))
    if ($Toolset -eq 'clang') {
        $task.Add('where clang-cl.exe >nul 2>&1')
        $task.Add('if errorlevel 1 echo [np] clang-cl.exe is not on PATH')
        $task.Add('if errorlevel 1 exit /b 13')
    }
    $task.Add('where cl.exe >nul 2>&1')
    $task.Add('if errorlevel 1 echo [np] cl.exe is not on PATH: the compiler environment was not initialised')
    $task.Add('if errorlevel 1 exit /b 13')
    if ($wantVer) {
        $task.Add(('echo %VCToolsVersion%| findstr /b /c:"{0}." >nul' -f $wantVer))
        $task.Add(('if errorlevel 1 echo [np] toolset mismatch: wanted {0}, the shell provides %VCToolsVersion%' -f $wantVer))
        $task.Add('if errorlevel 1 exit /b 13')
    }
    $task.Add(('cd /d "{0}"' -f $srcDir))
    $task.Add('if errorlevel 1 exit /b 9')
    $task.Add(('call "{0}\phpize.bat"' -f $develFull))
    $task.Add('if errorlevel 1 exit /b 10')
    $conf = 'call .\configure.bat %NP_CONFIGURE_ARGS% --with-prefix="' + $phpFull + '"'
    if ($Toolset -eq 'clang') { $conf += ' --with-toolset=clang' }
    $task.Add($conf)
    $task.Add('if errorlevel 1 exit /b 11')
    if ($MakefileZendDebug) {
        $task.Add('powershell -NoProfile -ExecutionPolicy Bypass -Command "$f=''Makefile''; $t=[IO.File]::ReadAllText($f); $t=$t -replace ''/D ZEND_DEBUG=0'',''/D ZEND_DEBUG=1'' -replace '' ?/D NDebug /D NDEBUG'',''''; [IO.File]::WriteAllText($f,$t)"')
        $task.Add('if errorlevel 1 exit /b 11')
    }
    $task.Add('nmake /nologo')
    $task.Add('if errorlevel 1 exit /b 12')
    $task.Add('exit /b 0')
    $taskPath = Join-Path $outFull 'task.bat'
    Write-BatchFile $taskPath $task.ToArray()

    $run = New-Object System.Collections.Generic.List[string]
    $run.Add('@echo off')
    if ($shellMode -eq 'sdk-starter') {
        $sArg = ''
        if ($wantVer) { $sArg = ' -s ' + $wantVer }
        $run.Add(('call "{0}"{1} -t {2}' -f $starterPath, $sArg, $taskPath))
        $run.Add('exit /b %ERRORLEVEL%')
    } else {
        $run.Add(('set "VSCMD_START_DIR={0}"' -f $srcDir))
        $run.Add('set "__VSCMD_ARG_NO_LOGO=yes"')
        $run.Add(('call "{0}\VC\Auxiliary\Build\vcvarsall.bat" amd64 -vcvars_ver={1}' -f $vsPath, $wantVer))
        $run.Add('if errorlevel 1 exit /b 13')
        $run.Add(('call "{0}\bin\phpsdk_setvars.bat"' -f $sdkFull))
        $run.Add('if errorlevel 1 exit /b 13')
        $run.Add(('call "{0}"' -f $taskPath))
        $run.Add('exit /b %ERRORLEVEL%')
    }
    $runPath = Join-Path $outFull 'run.bat'
    Write-BatchFile $runPath $run.ToArray()

    # ---- 3. run it
    $sw.Restart()
    $oldArgs = $env:NP_CONFIGURE_ARGS
    $oldPath = $env:PATH
    $env:NP_CONFIGURE_ARGS = $ConfigureArgs
    if ($llvmFull) { $env:PATH = $llvmFull + ';' + $env:PATH }
    Write-Step ("building in {0} (log: {1})" -f $srcDir, $log)
    try {
        & cmd.exe /c ('{0} > {1} 2>&1' -f $runPath, $log)
        $code = $LASTEXITCODE
    } finally {
        $env:NP_CONFIGURE_ARGS = $oldArgs
        $env:PATH = $oldPath
    }
    $script:Timing['build'] = [int]$sw.ElapsedMilliseconds
    $vc = Read-VcEnv $vcenv
    if ($vc.ContainsKey('VCToolsVersion')) { $script:Info['vc_tools_version'] = $vc['VCToolsVersion'] }
    $script:Info['build_log'] = $log
    if ($code -ne 0) {
        if (Test-Path -LiteralPath $log) {
            Write-Host '---- last lines of the build log ----'
            # cmd wrote the log in the console's OEM code page.
            $enc = [Console]::OutputEncoding
            $all = [System.IO.File]::ReadAllLines($log, $enc)
            $from = [Math]::Max(0, $all.Length - 40)
            for ($i = $from; $i -lt $all.Length; $i++) { Write-Host $all[$i] }
        }
        $what = @{ 9 = 'cannot enter the source copy'; 10 = 'phpize failed'; 11 = 'configure failed'; 12 = 'nmake failed'; 13 = 'the compiler environment is not usable or does not match -VcVars' }
        $msg = 'build task failed with exit code {0}' -f $code
        if ($what.ContainsKey([int]$code)) { $msg = '{0} (exit code {1}); see {2}' -f $what[[int]$code], $code, $log }
        Stop-Build $code $msg
    }
    if ($MakefileZendDebug) {
        $mf = Join-Path $srcDir 'Makefile'
        if ((Test-Path -LiteralPath $mf) -and ([System.IO.File]::ReadAllText($mf) -notmatch 'ZEND_DEBUG=1')) {
            Write-Warning '-MakefileZendDebug: ZEND_DEBUG=1 not found in the generated Makefile'
        }
    }

    # ---- 4. locate the DLL, compare linker versions
    $sw.Restart()
    $dllItem = @(Get-ChildItem -LiteralPath $srcDir -Recurse -Filter 'php_numpower.dll' | Sort-Object LastWriteTime -Descending)
    if ($dllItem.Count -eq 0) { Stop-Build 22 ("php_numpower.dll not found under {0}" -f $srcDir) }
    $dll = $dllItem[0].FullName
    $script:Info['dll'] = $dll
    # php8.dll (NTS), php8ts.dll (ZTS), with _debug for debug builds; php8apache2_4.dll and friends are SAPI modules.
    $coreItem = @(Get-ChildItem -LiteralPath $phpFull -Filter 'php8*.dll' | Where-Object { $_.Name -match '^php8(ts)?(_debug)?\.dll$' } | Sort-Object Name)
    if ($coreItem.Count -eq 0) { Stop-Build 2 ("no php8.dll / php8ts.dll core library in {0}" -f $phpFull) }
    $core = $coreItem[0].FullName
    $extLink = Get-LinkerVersion $dll
    $coreLink = Get-LinkerVersion $core
    $script:Info['linker'] = $extLink.Text
    $script:Info['core_dll'] = $coreItem[0].Name
    $script:Info['core_linker'] = $coreLink.Text
    $script:Timing['linker_check'] = [int]$sw.ElapsedMilliseconds
    Write-Step ("linker: extension {0}, core {1} ({2})" -f $extLink.Text, $coreLink.Text, $coreItem[0].Name)
    if (-not (Test-LinkerAccepted $extLink $coreLink)) {
        Stop-Build 20 ("the extension was linked with {0}, which is newer than the {1} core linker {2}: PHP refuses it (Can't load module ... linked with {0}, but the core is linked with {2}). Rebuild with an older toolset, for example -VcVars 14.41 (VS 2022) or 14.29 (VS 2019 for PHP 8.3)." -f $extLink.Text, $coreItem[0].Name, $coreLink.Text)
    }
    if (($extLink.Major -eq $coreLink.Major) -and ($extLink.Minor -gt $coreLink.Minor)) {
        Write-Warning ("extension linker {0} is newer than the core's {1} but inside the band PHP accepts" -f $extLink.Text, $coreLink.Text)
    }

    # ---- 5. load check
    $sw.Restart()
    $oldPath = $env:PATH
    try {
        if ($AsanRuntimeOnPath) {
            $asanDir = ''
            if ($vc.ContainsKey('VCToolsInstallDir')) { $asanDir = Join-Path $vc['VCToolsInstallDir'] 'bin\Hostx64\x64' }
            if (-not $asanDir -or -not (Test-Path -LiteralPath $asanDir)) { Stop-Build 21 'cannot locate the active MSVC bin\Hostx64\x64 for -AsanRuntimeOnPath' }
            $env:PATH = $asanDir + ';' + $env:PATH
            $script:Info['asan_dir'] = $asanDir
        }
        $r = Invoke-Capture $phpExe @('-n', '-d', ('extension=' + $dll), '-r', "exit(extension_loaded('numpower') ? 0 : 3);")
    } finally {
        $env:PATH = $oldPath
    }
    $script:Timing['load_check'] = [int]$sw.ElapsedMilliseconds
    $script:Info['load_check'] = [ordered]@{ exit_code = $r.ExitCode; output = $r.Output.Trim() }
    if ($r.ExitCode -ne 0 -or $r.Output -cmatch "Can't load module|Unable to load|Warning") {
        Stop-Build 21 ("load check failed (exit code {0}): {1}" -f $r.ExitCode, $r.Output.Trim())
    }
    Write-Step 'load check passed'
}

$exitCode = 0
$errorText = $null
try {
    Invoke-Build
} catch {
    $exitCode = 1
    if ($_.Exception.Data.Contains('code')) { $exitCode = [int]$_.Exception.Data['code'] }
    $errorText = $_.Exception.Message
}

$result = [ordered]@{ result = $(if ($exitCode -eq 0) { 'pass' } else { 'fail' }) }
foreach ($k in $script:Info.Keys) { $result[$k] = $script:Info[$k] }
$result['durations_ms'] = $script:Timing
if ($errorText) { $result['error'] = $errorText }
Write-Output ($result | ConvertTo-Json -Depth 5 -Compress)
if ($errorText) { [Console]::Error.WriteLine('build-ext-windows: ERROR: ' + $errorText) }
exit $exitCode
