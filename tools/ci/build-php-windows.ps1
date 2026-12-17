# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#ci-matrix, docs/spec/build.md#sanitizer-presets, docs/spec/binding.md#leak-checks
# References: PHP SDK binary tools (starter scripts, phpsdk_deps), php-src Windows build (buildconf, configure, nmake targets)

<#
.SYNOPSIS
Builds a debug or ASan PHP from source on Windows and stages it as an install prefix.

.DESCRIPTION
Official Windows binaries exist for release builds only. The debug (ZEND_DEBUG=1) and
ASan flavours that the extension test jobs need are built here from a PHP source zip
(or source directory) with the PHP SDK, installed into -Out, and the matching devel
files are copied to <Out>\devel so that the extension can be built against that very
build. A load check ends every run; build-info.json records what was built.

Layout (all next to -Out):
  <Out>        install prefix: php.exe, ext\, devel\, build-info.json
  <Out>.src    fresh copy of the sources, created on every run (so no stale objects)
  <Out>.log    task batch files and per-step logs

Exit code 0 on success, 1 on any failure. Paths must not contain blanks.

.PARAMETER Version
PHP version, for example 8.6.0. The built php.exe must report exactly this version.

.PARAMETER Ts
nts or ts (Windows builds are thread safe by default, so nts adds --disable-zts).

.PARAMETER Variant
debug (--enable-debug) or asan (--enable-sanitizer --enable-debug-pack, no --enable-debug).
asan needs PHP 8.5 or later: the 8.3 and 8.4 build systems honour --enable-sanitizer only
with the clang toolset, so an MSVC build of those branches would silently be a plain
release build. Use build-php.sh on Linux for ASan builds of 8.3 and 8.4. The load check of
an asan build proves the sanitizer (see the load check section in the script).

.PARAMETER SrcZip
The php-x.y.z-src.zip archive. Exactly one of -SrcZip and -SrcDir is required.

.PARAMETER SrcDir
A source directory. It is copied, never built in place.

.PARAMETER Sdk
Root of the PHP SDK binary tools (the directory with the phpsdk-vsNN-x64.bat starters).

.PARAMETER Deps
Directory for the bundled libraries (managed by phpsdk_deps). Required unless -NoDeps.

.PARAMETER Out
Install prefix. Must be empty, absent, or left by an earlier run of this script (a failed run counts).

.PARAMETER Starter
vs17 or vs18: which PHP SDK starter selects the Visual Studio instance.
Default: vs18 when the CRT is vs18, else vs17.

.PARAMETER VcVars
Optional MSVC toolset version, for example 14.29. It is applied inside the task with
vcvarsall -vcvars_ver after the starter has set up the shell (the starter's own -s switch
asks vswhere for the newest Visual Studio, which may not contain the requested toolset).

.PARAMETER Crt
vs16, vs17 or vs18: the dependency series for phpsdk_deps. Default by branch:
8.3 vs16, 8.4 and 8.5 vs17, 8.6 and later vs18.

.PARAMETER NoDeps
Minimal build without libraries: phpsdk_deps is skipped and gmp is left out.

.EXAMPLE
.\build-php-windows.ps1 -Version 8.6.0 -Ts nts -Variant debug -SrcZip .\php-8.6.0-src.zip -Sdk .\php-sdk -Deps .\deps-vs18 -Out .\out\php-8.6.0-nts-debug
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][ValidateSet('nts', 'ts')][string]$Ts,
    [Parameter(Mandatory = $true)][ValidateSet('debug', 'asan')][string]$Variant,
    [string]$SrcZip = '',
    [string]$SrcDir = '',
    [Parameter(Mandatory = $true)][string]$Sdk,
    [string]$Deps = '',
    [Parameter(Mandatory = $true)][string]$Out,
    [ValidateSet('vs17', 'vs18')][string]$Starter = '',
    [string]$VcVars = '',
    [ValidateSet('vs16', 'vs17', 'vs18')][string]$Crt = '',
    [switch]$NoDeps
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0
$swTotal = [System.Diagnostics.Stopwatch]::StartNew()

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

function Write-Step([string]$Message) {
    Write-Host ('[build-php-windows] ' + $Message)
}

function Get-FullPath([string]$Path) {
    $p = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
    $p = [System.IO.Path]::GetFullPath($p)
    if ($p.Length -gt 3) { $p = $p.TrimEnd('\') }
    return $p
}

function Test-HasBlank([string]$Path) {
    return ($Path -match '\s')
}

function Test-IsUnder([string]$Child, [string]$Parent) {
    $c = $Child.TrimEnd('\') + '\'
    $p = $Parent.TrimEnd('\') + '\'
    return $c.StartsWith($p, [System.StringComparison]::OrdinalIgnoreCase)
}

function Get-Sha256OfText([string]$Text) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $bytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes($Text)
    return ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant()
}

function Write-TextFile([string]$Path, [string]$Text, [bool]$Crlf) {
    $t = $Text.Replace("`r`n", "`n")
    if ($Crlf) { $t = $t.Replace("`n", "`r`n") }
    [System.IO.File]::WriteAllText($Path, $t, (New-Object System.Text.UTF8Encoding($false)))
}

function Remove-Tree([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    # rd is much faster than Remove-Item on a PHP source tree (tens of thousands of files)
    & $env:ComSpec /d /c rd /s /q $Path | Out-Null
    if (Test-Path -LiteralPath $Path) { throw ('could not remove ' + $Path) }
}

# Names of environment variables that a Visual Studio shell (or an earlier SDK shell)
# leaves behind. They are dropped for child processes so that the task always starts
# from a clean shell and vcvarsall does not see a half initialised one.
$script:VsEnvPattern = '^(VSCMD_.*|__VSCMD_.*|VCINSTALLDIR|VCIDEInstallDir|VCToolsInstallDir|VCToolsRedistDir|VCToolsVersion|VSINSTALLDIR|VisualStudioVersion|VS\d+COMNTOOLS|DevEnvDir|WindowsSdkDir|WindowsSDKVersion|WindowsSDKLibVersion|WindowsSdkBinPath|WindowsSdkVerBinPath|WindowsLibPath|UCRTVersion|UniversalCRTSdkDir|ExtensionSdkDir|EXTENSIONSDKDIR|INCLUDE|LIB|LIBPATH|Framework.*|NETFXSDK.*|CommandPromptType|Platform|PHP_SDK_.*|PHP_BUILDCONF_PATH|PHPRC|PHP_INI_SCAN_DIR)$'

function New-StartInfo([string]$File, [string]$ArgLine, [string]$WorkDir, [hashtable]$ExtraEnv, [bool]$CleanVsEnv) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $File
    $psi.Arguments = $ArgLine
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    if ($WorkDir) { $psi.WorkingDirectory = $WorkDir }
    if ($CleanVsEnv) {
        $names = @($psi.EnvironmentVariables.Keys | ForEach-Object { [string]$_ })
        $preinit = $null
        if ($psi.EnvironmentVariables.ContainsKey('__VSCMD_PREINIT_PATH')) {
            $preinit = [string]$psi.EnvironmentVariables['__VSCMD_PREINIT_PATH']
        }
        foreach ($n in $names) {
            if ($n -match $script:VsEnvPattern) { $psi.EnvironmentVariables.Remove($n) }
        }
        if ($preinit) { $psi.EnvironmentVariables['PATH'] = $preinit }
    }
    foreach ($k in $ExtraEnv.Keys) { $psi.EnvironmentVariables[[string]$k] = [string]$ExtraEnv[$k] }
    return $psi
}

# Runs a process, prints its (stdout+stderr merged by cmd) lines and copies them to a log file.
function Invoke-Streamed([System.Diagnostics.ProcessStartInfo]$Psi, [string]$LogPath) {
    $writer = New-Object System.IO.StreamWriter($LogPath, $false, (New-Object System.Text.UTF8Encoding($false)))
    try {
        $p = [System.Diagnostics.Process]::Start($Psi)
        while ($true) {
            $line = $p.StandardOutput.ReadLine()
            if ($null -eq $line) { break }
            Write-Host $line
            $writer.WriteLine($line)
        }
        $p.WaitForExit()
        return $p.ExitCode
    }
    finally {
        $writer.Dispose()
    }
}

# Runs a process with both streams captured (used for php.exe checks).
function Invoke-Capture([string]$File, [string]$ArgLine, [hashtable]$ExtraEnv, [int]$TimeoutSec) {
    $psi = New-StartInfo $File $ArgLine '' $ExtraEnv $false
    $psi.RedirectStandardError = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($TimeoutSec * 1000)) {
        try { $p.Kill() } catch { }
        throw ('timeout after ' + $TimeoutSec + 's: ' + $File + ' ' + $ArgLine)
    }
    $p.WaitForExit()
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Out = $outTask.Result; Err = $errTask.Result }
}

function Convert-RvaToOffset([object[]]$Sections, [int64]$Rva) {
    foreach ($s in $Sections) {
        if (($Rva -ge $s.Va) -and ($Rva -lt ($s.Va + $s.Size))) { return ($Rva - $s.Va + $s.Raw) }
    }
    return [int64]-1
}

# Lower-cased names of the DLLs in the regular import table of a PE image (PE32 or PE32+),
# read straight from the file: DOS header, PE header, section table, import directory.
function Get-PeImportNames([string]$Path) {
    $names = New-Object System.Collections.Generic.List[string]
    $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    try {
        $br = New-Object System.IO.BinaryReader($fs)
        if ($fs.Length -lt 64) { throw ($Path + ' is not a PE image (too short)') }
        $fs.Position = 0
        if ([int]$br.ReadUInt16() -ne 0x5A4D) { throw ($Path + ' is not a PE image (no MZ signature)') }
        $fs.Position = 0x3C
        $pe = [int64]$br.ReadUInt32()
        if (($pe -lt 64) -or (($pe + 24) -gt $fs.Length)) { throw ($Path + ': PE header out of range') }
        $fs.Position = $pe
        if ([int64]$br.ReadUInt32() -ne 0x00004550) { throw ($Path + ': bad PE signature') }
        $fs.Position = $pe + 6
        $sectionCount = [int]$br.ReadUInt16()
        $fs.Position = $pe + 20
        $optSize = [int64]$br.ReadUInt16()
        $opt = $pe + 24
        $fs.Position = $opt
        $magic = [int]$br.ReadUInt16()
        $dirOffset = [int64]0
        if ($magic -eq 0x10B) { $dirOffset = $opt + 96 }
        elseif ($magic -eq 0x20B) { $dirOffset = $opt + 112 }
        else { throw ($Path + ': unknown optional header magic ' + $magic) }
        # data directory 1 is the import table; each entry is an RVA and a size
        $fs.Position = $dirOffset + 8
        $importRva = [int64]$br.ReadUInt32()
        if ($importRva -eq 0) { return @() }
        $sections = New-Object System.Collections.Generic.List[object]
        $sectionTable = $opt + $optSize
        for ($i = 0; $i -lt $sectionCount; $i++) {
            $fs.Position = $sectionTable + (40 * $i) + 8
            $virtualSize = [int64]$br.ReadUInt32()
            $va = [int64]$br.ReadUInt32()
            $rawSize = [int64]$br.ReadUInt32()
            $raw = [int64]$br.ReadUInt32()
            $size = $virtualSize
            if ($rawSize -gt $size) { $size = $rawSize }
            $sections.Add([pscustomobject]@{ Va = $va; Size = $size; Raw = $raw })
        }
        $secs = $sections.ToArray()
        $desc = Convert-RvaToOffset $secs $importRva
        if ($desc -lt 0) { throw ($Path + ': import directory is not inside any section') }
        for ($n = 0; $n -lt 4096; $n++) {
            $fs.Position = $desc + (20 * $n)
            $first = [int64]$br.ReadUInt32()
            $stamp = [int64]$br.ReadUInt32()
            $chain = [int64]$br.ReadUInt32()
            $nameRva = [int64]$br.ReadUInt32()
            $thunk = [int64]$br.ReadUInt32()
            if (($nameRva -eq 0) -and ($first -eq 0) -and ($thunk -eq 0)) { break }
            $nameOffset = Convert-RvaToOffset $secs $nameRva
            if ($nameOffset -lt 0) { throw ($Path + ': an import name is not inside any section') }
            $fs.Position = $nameOffset
            $sb = New-Object System.Text.StringBuilder
            while ($sb.Length -lt 260) {
                $b = $fs.ReadByte()
                if ($b -le 0) { break }
                [void]$sb.Append([char]$b)
            }
            $names.Add($sb.ToString().ToLowerInvariant())
        }
    }
    finally {
        $fs.Dispose()
    }
    return $names.ToArray()
}

# Proof that an install prefix holds an AddressSanitizer build. php.exe or a php8*.dll must import
# a clang_rt.asan* runtime DLL (the MSVC /fsanitize=address runtime), and "php -i" must say
# "Debug Build => yes". Returns the image and DLL that proved it plus a list of problems.
function Get-AsanProof([string]$Prefix, [System.Collections.IDictionary]$PhpInfo) {
    $problems = New-Object System.Collections.Generic.List[string]
    $images = New-Object System.Collections.Generic.List[string]
    $exe = Join-Path $Prefix 'php.exe'
    if (Test-Path -LiteralPath $exe -PathType Leaf) { $images.Add($exe) }
    foreach ($f in @(Get-ChildItem -LiteralPath $Prefix -File -Filter 'php8*.dll')) { $images.Add($f.FullName) }
    $foundImage = ''
    $foundDll = ''
    foreach ($img in $images) {
        $imports = @()
        try { $imports = @(Get-PeImportNames $img) }
        catch { $problems.Add('cannot read the import table of ' + (Split-Path -Leaf $img) + ': ' + $_.Exception.Message); continue }
        foreach ($dll in $imports) {
            if (($dll -like 'clang_rt.asan*') -and (-not $foundDll)) { $foundImage = (Split-Path -Leaf $img); $foundDll = $dll }
        }
    }
    if (-not $foundDll) {
        $problems.Add('ASan proof missing: neither php.exe nor php8*.dll imports a clang_rt.asan* DLL, so the build is not instrumented')
    }
    $debugBuild = ''
    if ($PhpInfo.Contains('Debug Build')) { $debugBuild = [string]$PhpInfo['Debug Build'] }
    if ($debugBuild -ne 'yes') {
        $shown = $debugBuild
        if (-not $shown) { $shown = '(not reported)' }
        $problems.Add('ASan proof missing: php -i reports Debug Build => ' + $shown + ', expected yes')
    }
    return [pscustomobject]@{ Image = $foundImage; Dll = $foundDll; Problems = $problems.ToArray() }
}

function Show-LogTail([string]$Path, [int]$Lines) {
    if (Test-Path -LiteralPath $Path) {
        Write-Host ('--- last ' + $Lines + ' lines of ' + (Split-Path -Leaf $Path) + ' ---')
        Get-Content -LiteralPath $Path -Tail $Lines | ForEach-Object { Write-Host $_ }
        Write-Host '--- end ---'
    }
}

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

try {
    # ----- parameters -----
    if ($Version -notmatch '^(\d+)\.(\d+)\.(\d+)([A-Za-z][A-Za-z0-9.]*)?$') {
        throw ('-Version must look like 8.x.y, got ' + $Version)
    }
    $verMajor = [int]$Matches[1]
    $verMinor = [int]$Matches[2]
    $branch = '' + $verMajor + '.' + $verMinor
    $Ts = $Ts.ToLowerInvariant()
    $Variant = $Variant.ToLowerInvariant()

    # PHP 8.3 and 8.4 honour --enable-sanitizer only with the clang toolset; with
    # MSVC cl they quietly build a plain release PHP, so refuse before doing any work
    if (($Variant -eq 'asan') -and (($verMajor -lt 8) -or (($verMajor -eq 8) -and ($verMinor -lt 5)))) {
        throw ('-Variant asan needs PHP 8.5 or later (got ' + $Version + '): MSVC builds of PHP 8.3 and 8.4 cannot enable ASan; use Linux (build-php.sh --variant asan) for those branches')
    }

    $newer = ($verMajor -gt 8) -or (($verMajor -eq 8) -and ($verMinor -ge 6))
    if ([string]::IsNullOrEmpty($Crt)) {
        if ($newer) { $Crt = 'vs18' }
        elseif (($verMajor -eq 8) -and ($verMinor -ge 4)) { $Crt = 'vs17' }
        else { $Crt = 'vs16' }
    }
    $Crt = $Crt.ToLowerInvariant()
    if ([string]::IsNullOrEmpty($Starter)) {
        if ($Crt -eq 'vs18') { $Starter = 'vs18' } else { $Starter = 'vs17' }
    }
    $Starter = $Starter.ToLowerInvariant()

    $haveZip = -not [string]::IsNullOrEmpty($SrcZip)
    $haveDir = -not [string]::IsNullOrEmpty($SrcDir)
    if ($haveZip -eq $haveDir) { throw 'give exactly one of -SrcZip and -SrcDir' }
    if ((-not $NoDeps) -and [string]::IsNullOrEmpty($Deps)) { throw '-Deps is required unless -NoDeps is given' }
    if ($VcVars -and ($VcVars -notmatch '^\d+\.\d+(\.\d+)?$')) { throw ('-VcVars must look like 14.29, got ' + $VcVars) }

    $sdkRoot = Get-FullPath $Sdk
    $outDir = Get-FullPath $Out
    $depsDir = ''
    if (-not $NoDeps) { $depsDir = Get-FullPath $Deps }
    $zipPath = ''
    $srcInput = ''
    if ($haveZip) { $zipPath = Get-FullPath $SrcZip } else { $srcInput = Get-FullPath $SrcDir }
    $srcDirOut = $outDir + '.src'
    $logDir = $outDir + '.log'

    foreach ($pair in @(@('-Sdk', $sdkRoot), @('-Out', $outDir), @('-Deps', $depsDir))) {
        if (Test-HasBlank $pair[1]) { throw ($pair[0] + ' must not contain blanks (the PHP SDK tools break on them)') }
    }
    if (($outDir.Length + 20) -gt 90) { Write-Step 'warning: -Out is long; the PHP SDK build can fail on long paths' }

    # ----- preflight -----
    $starterBat = Join-Path $sdkRoot ('phpsdk-' + $Starter + '-x64.bat')
    $sevenZip = Join-Path $sdkRoot 'bin\7za.exe'
    if (-not (Test-Path -LiteralPath $starterBat)) { throw ('PHP SDK starter not found: ' + $starterBat) }
    if (-not (Test-Path -LiteralPath (Join-Path $sdkRoot 'bin\phpsdk_deps.bat'))) { throw 'not a PHP SDK root: bin\phpsdk_deps.bat is missing' }
    if ($haveZip -and (-not (Test-Path -LiteralPath $zipPath -PathType Leaf))) { throw ('source zip not found: ' + $zipPath) }
    if ($haveZip -and (-not (Test-Path -LiteralPath $sevenZip))) { throw ('7za.exe not found in the SDK: ' + $sevenZip) }
    if ($haveDir -and (-not (Test-Path -LiteralPath $srcInput -PathType Container))) { throw ('source directory not found: ' + $srcInput) }

    $scriptSha = Get-Sha256OfText ([System.IO.File]::ReadAllText($PSCommandPath))
    $cacheKey = 'php-' + $Version + '-' + $Ts + '-' + $Variant + '-' + $Crt
    if ($VcVars) { $cacheKey += '-tc' + $VcVars }
    if ($NoDeps) { $cacheKey += '-nodeps' }
    $cacheKey += '-' + $scriptSha

    Write-Step ('version ' + $Version + ' (branch ' + $branch + '), ' + $Ts + ', ' + $Variant + ', starter ' + $Starter + ', crt ' + $Crt)

    # ----- clean slate -----
    if (Test-Path -LiteralPath $outDir) {
        $existing = @(Get-ChildItem -LiteralPath $outDir -Force)
        $ours = (Test-Path -LiteralPath (Join-Path $outDir 'build-info.json')) -or (Test-Path -LiteralPath (Join-Path $logDir 'task.bat'))
        if (($existing.Count -gt 0) -and (-not $ours)) {
            throw ('refusing to reuse a non-empty -Out that is not the output of this script: ' + $outDir)
        }
    }
    foreach ($guard in @($sdkRoot, $depsDir, $srcInput, $zipPath, (Get-Location).Path)) {
        if ($guard -and (Test-IsUnder $guard $outDir)) { throw ('-Out must not contain ' + $guard) }
    }
    Remove-Tree $outDir
    Remove-Tree $srcDirOut
    Remove-Tree $logDir
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null

    # ----- sources -----
    New-Item -ItemType Directory -Force -Path $srcDirOut | Out-Null
    if ($haveZip) {
        Write-Step ('extracting ' + (Split-Path -Leaf $zipPath))
        & $sevenZip x -y -bso0 -bsp0 ('-o' + $srcDirOut) $zipPath
        if ($LASTEXITCODE -ne 0) { throw ('7za failed with exit code ' + $LASTEXITCODE) }
    }
    else {
        Write-Step 'copying the source directory'
        $skip = @('.git', 'x64', 'x86', 'arm64') | ForEach-Object { Join-Path $srcInput $_ }
        & robocopy $srcInput $srcDirOut /MIR /NFL /NDL /NJH /NJS /NP /XD @skip | Out-Null
        if ($LASTEXITCODE -ge 8) { throw ('robocopy failed with exit code ' + $LASTEXITCODE) }
    }
    $srcRoot = $srcDirOut
    if (-not (Test-Path -LiteralPath (Join-Path $srcRoot 'buildconf.bat'))) {
        $sub = @(Get-ChildItem -LiteralPath $srcDirOut -Directory | Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'buildconf.bat') })
        if ($sub.Count -eq 1) { $srcRoot = $sub[0].FullName } else { throw 'buildconf.bat not found in the sources' }
    }

    # ----- configure arguments -----
    $opcacheMode = 'shared'
    if ($newer -or (($verMajor -eq 8) -and ($verMinor -ge 5))) { $opcacheMode = 'builtin' }
    $cfg = New-Object System.Collections.Generic.List[string]
    if ($Variant -eq 'debug') {
        $cfg.Add('--enable-debug')
    }
    else {
        # php-src rejects --enable-sanitizer together with --enable-debug and wants the debug pack
        $cfg.Add('--enable-sanitizer')
        $cfg.Add('--enable-debug-pack')
    }
    foreach ($a in @('--disable-all', '--enable-cli', '--enable-cgi', '--enable-phpdbg', '--enable-tokenizer', '--enable-ctype', '--enable-zend-test=shared')) { $cfg.Add($a) }
    if (-not $NoDeps) { $cfg.Add('--with-gmp=shared') }
    if ($Ts -eq 'nts') { $cfg.Add('--disable-zts') } else { $cfg.Add('--enable-zts') }
    # opcache: 8.3 and 8.4 build it as a shared extension; 8.5 and later always build it in.
    # --disable-all switches the JIT off, so it is requested again by the task when offered.
    $opcachePre = ''
    if ($opcacheMode -eq 'shared') { $opcachePre = '--enable-opcache=shared' }
    $configureArgs = ($cfg.ToArray()) -join ' '

    $phpBuildArg = ''
    if ($NoDeps) {
        $emptyDeps = Join-Path $logDir 'no-deps'
        New-Item -ItemType Directory -Force -Path $emptyDeps | Out-Null
        $phpBuildArg = '--with-php-build=' + $emptyDeps
    }
    else {
        $phpBuildArg = '--with-php-build=' + $depsDir
    }

    # ----- task batch -----
    $L = New-Object System.Collections.Generic.List[string]
    $L.Add('@echo off')
    $L.Add('rem Generated by build-php-windows.ps1; do not edit.')
    $L.Add('setlocal enableextensions')
    $L.Add('set __VSCMD_ARG_NO_LOGO=yes')
    $L.Add('cd /d "%NP_SRC%"')
    $L.Add('if errorlevel 1 exit /b 20')
    $L.Add('if "%NP_VCVARS%"=="" goto vcvars_ok')
    $L.Add('echo [np] pinning MSVC toolset %NP_VCVARS%')
    $L.Add('call "%VSINSTALLDIR%VC\Auxiliary\Build\vcvarsall.bat" amd64 -vcvars_ver=%NP_VCVARS%')
    $L.Add('if errorlevel 1 exit /b 21')
    $L.Add('call "%NP_SDK%\bin\phpsdk_setvars.bat"')
    $L.Add('if errorlevel 1 exit /b 21')
    $L.Add('echo %VCToolsVersion%|findstr /b /l /c:"%NP_VCVARS%" >nul')
    $L.Add('if errorlevel 1 exit /b 21')
    $L.Add(':vcvars_ok')
    $L.Add('>"%NP_LOG%\toolset.txt" echo PHP_SDK_VS=%PHP_SDK_VS%')
    $L.Add('>>"%NP_LOG%\toolset.txt" echo VCToolsVersion=%VCToolsVersion%')
    $L.Add('>>"%NP_LOG%\toolset.txt" echo VCToolsInstallDir=%VCToolsInstallDir%')
    $L.Add('>>"%NP_LOG%\toolset.txt" echo VSINSTALLDIR=%VSINSTALLDIR%')
    $L.Add('cl 2>&1 | findstr /b /c:"Microsoft (R) C/C++" >> "%NP_LOG%\toolset.txt"')
    $L.Add('if "%NP_NODEPS%"=="1" goto deps_ok')
    $L.Add('echo [np] phpsdk_deps: branch %NP_BRANCH%, crt %NP_CRT%')
    # phpsdk_deps compares --crt with the CRT of the active SDK shell. A deliberate mismatch
    # (for example vs16 libraries with the vs17 shell, which link compatibly) is allowed by
    # naming the wanted CRT for this single call.
    $L.Add('set "NP_SHELL_VS=%PHP_SDK_VS%"')
    $L.Add('set "PHP_SDK_VS=%NP_CRT%"')
    $L.Add('call phpsdk_deps --update --no-backup --branch %NP_BRANCH% --stability stable --deps "%NP_DEPS%" --crt %NP_CRT% > "%NP_LOG%\deps.log" 2>&1')
    $L.Add('set "NP_RC=%ERRORLEVEL%"')
    $L.Add('set "PHP_SDK_VS=%NP_SHELL_VS%"')
    $L.Add('if not "%NP_RC%"=="0" exit /b 31')
    $L.Add(':deps_ok')
    $L.Add('echo [np] buildconf')
    $L.Add('call .\buildconf.bat --force > "%NP_LOG%\buildconf.log" 2>&1')
    $L.Add('if not exist configure.js exit /b 32')
    $L.Add('if not exist configure.bat exit /b 32')
    $L.Add('echo [np] configure --help')
    $L.Add('call .\configure.bat --help > "%NP_LOG%\configure-help.txt" 2>&1')
    $L.Add('set "NP_JIT_ARG="')
    $L.Add('findstr /c:"--enable-opcache-jit  " /c:"--disable-opcache-jit  " "%NP_LOG%\configure-help.txt" >nul')
    $L.Add('if not errorlevel 1 set "NP_JIT_ARG=--enable-opcache-jit"')
    $L.Add('>"%NP_LOG%\jit-switch.txt" echo JIT_SWITCH=%NP_JIT_ARG%')
    # before 8.5 the JIT switch is part of the contract; stop when this branch does not offer it
    $L.Add('if "%NP_OPCACHE_PRE%"=="" goto jit_ok')
    $L.Add('if "%NP_JIT_ARG%"=="" echo [np] configure --help offers no opcache-jit switch on this branch & exit /b 39')
    $L.Add(':jit_ok')
    $L.Add('set "NP_FINAL_ARGS=%NP_CONFIGURE_ARGS% %NP_OPCACHE_PRE% %NP_JIT_ARG%"')
    $L.Add('echo [np] configure %NP_FINAL_ARGS%')
    $L.Add('>"%NP_LOG%\configure-args.txt" echo %NP_FINAL_ARGS%')
    $L.Add('call .\configure.bat %NP_PHP_BUILD_ARG% --disable-test-ini --with-prefix=%NP_OUT% %NP_FINAL_ARGS% > "%NP_LOG%\configure.log" 2>&1')
    $L.Add('set "NP_RC=%ERRORLEVEL%"')
    $L.Add('if not "%NP_RC%"=="0" exit /b 33')
    $L.Add('findstr /c:"invalid, and therefore ignored" "%NP_LOG%\configure.log" >nul')
    $L.Add('if not errorlevel 1 exit /b 34')
    $L.Add('echo [np] nmake')
    $L.Add('nmake /nologo > "%NP_LOG%\nmake.log" 2>&1')
    $L.Add('if errorlevel 1 exit /b 35')
    $L.Add('echo [np] nmake install')
    $L.Add('nmake /nologo install > "%NP_LOG%\install.log" 2>&1')
    $L.Add('if errorlevel 1 exit /b 36')
    $L.Add('echo [np] nmake build-devel')
    $L.Add('nmake /nologo build-devel > "%NP_LOG%\devel.log" 2>&1')
    $L.Add('if errorlevel 1 exit /b 37')
    $L.Add('set "NP_DEVEL="')
    $L.Add('for /d %%D in ("%NP_SRC%\x64\*") do for /d %%E in ("%%D\php-*-devel-*") do set "NP_DEVEL=%%E"')
    $L.Add('if "%NP_DEVEL%"=="" exit /b 38')
    $L.Add('echo [np] devel files: %NP_DEVEL%')
    $L.Add('xcopy /E /I /Y /Q "%NP_DEVEL%" "%NP_OUT%\devel" > nul')
    $L.Add('if errorlevel 1 exit /b 38')
    $L.Add('exit /b 0')
    $taskBat = Join-Path $logDir 'task.bat'
    Write-TextFile $taskBat (($L.ToArray()) -join "`n") $true

    $taskEnv = @{
        NP_SRC            = $srcRoot
        NP_OUT            = $outDir
        NP_LOG            = $logDir
        NP_SDK            = $sdkRoot
        NP_DEPS           = $depsDir
        NP_BRANCH         = $branch
        NP_CRT            = $Crt
        NP_NODEPS         = $(if ($NoDeps) { '1' } else { '0' })
        NP_VCVARS         = $VcVars
        NP_PHP_BUILD_ARG  = $phpBuildArg
        NP_CONFIGURE_ARGS = $configureArgs
        NP_OPCACHE_PRE    = $opcachePre
    }

    # ----- run the task in the PHP SDK shell -----
    Write-Step ('running the task with ' + (Split-Path -Leaf $starterBat))
    $argLine = '/d /c ' + $starterBat + ' -t ' + $taskBat + ' 2>&1'
    $psi = New-StartInfo $env:ComSpec $argLine $srcRoot $taskEnv $true
    $rc = Invoke-Streamed $psi (Join-Path $logDir 'task.log')

    if ($rc -ne 0) {
        $stepLogs = @{
            21 = 'task.log'; 31 = 'deps.log'; 32 = 'buildconf.log'; 33 = 'configure.log'; 34 = 'configure.log'
            35 = 'nmake.log'; 36 = 'install.log'; 37 = 'devel.log'
        }
        $what = @{
            20 = 'cd into the source tree'; 21 = 'pinning the MSVC toolset (-VcVars)'; 31 = 'phpsdk_deps'; 32 = 'buildconf'
            33 = 'configure'; 34 = 'configure (it ignored an unknown switch, listed below)'; 39 = 'configure --help offers no opcache-jit switch (see configure-help.txt)'
            35 = 'nmake'; 36 = 'nmake install'; 37 = 'nmake build-devel'; 38 = 'copying the devel files'
        }
        $label = 'the SDK shell (starter exit code ' + $rc + ')'
        if ($what.ContainsKey([int]$rc)) { $label = $what[[int]$rc] }
        if ($stepLogs.ContainsKey([int]$rc)) { Show-LogTail (Join-Path $logDir $stepLogs[[int]$rc]) 40 }
        if ($rc -eq 34) {
            Write-Host 'Switches that configure ignored (check configure-help.txt for the real name on this branch):'
            Select-String -LiteralPath (Join-Path $logDir 'configure.log') -Pattern 'invalid, and therefore ignored' -Context 0, 6 |
                ForEach-Object { $_.Context.PostContext | ForEach-Object { Write-Host $_ } }
        }
        throw ('failed in ' + $label + ' with exit code ' + $rc + '; logs are in ' + $logDir)
    }

    # ----- toolset facts written by the task -----
    $toolset = @{}
    $clBanner = ''
    foreach ($line in (Get-Content -LiteralPath (Join-Path $logDir 'toolset.txt'))) {
        if ($line -match '^([A-Za-z_]+)=(.*)$') { $toolset[$Matches[1]] = $Matches[2] }
        elseif ($line -match '^Microsoft.*?(\d+\.\d+\.\d+)') { $clBanner = 'cl ' + $Matches[1] }
    }
    $toolsetVersion = ''
    if ($toolset.ContainsKey('VCToolsVersion')) { $toolsetVersion = $toolset['VCToolsVersion'] }
    $jitSwitch = ''
    $jitLine = Get-Content -LiteralPath (Join-Path $logDir 'jit-switch.txt') | Select-Object -First 1
    if ($jitLine -match '^JIT_SWITCH=(.*)$') { $jitSwitch = $Matches[1].Trim() }
    $finalArgs = ((Get-Content -LiteralPath (Join-Path $logDir 'configure-args.txt') | Select-Object -First 1) -replace '\s+', ' ').Trim()
    Write-Step ('opcache mode: ' + $opcacheMode + '; JIT switch offered by configure --help: ' + $(if ($jitSwitch) { $jitSwitch } else { 'none' }))

    # ----- load check -----
    Write-Step 'load check'
    $phpExe = Join-Path $outDir 'php.exe'
    if (-not (Test-Path -LiteralPath $phpExe)) { throw 'php.exe was not installed into -Out' }
    $extDir = Join-Path $outDir 'ext'
    $runEnv = @{}
    if ($toolset.ContainsKey('VCToolsInstallDir')) {
        # the ASan runtime DLL lives next to the compiler
        $asanDir = Join-Path $toolset['VCToolsInstallDir'] 'bin\Hostx64\x64'
        if (Test-Path -LiteralPath $asanDir) { $runEnv['PATH'] = $asanDir + ';' + $env:PATH }
    }
    $runEnv['ASAN_OPTIONS'] = 'detect_leaks=0'

    $extFlags = '-n -d display_errors=stderr -d extension_dir=' + $extDir + ' -d extension=zend_test'
    if (-not $NoDeps) { $extFlags += ' -d extension=gmp' }
    if ($opcacheMode -eq 'shared') { $extFlags += ' -d zend_extension=opcache' }
    $jitFlags = ' -d opcache.enable_cli=1 -d opcache.file_update_protection=0 -d opcache.jit_buffer_size=16M -d opcache.jit=tracing'

    $checkPhp = Join-Path $logDir 'check.php'
    $checkSrc = @'
<?php
$o = array();
$o['version'] = PHP_VERSION;
// PHP 8.6 made these constants booleans, older branches use integers
$o['php_debug'] = (int)PHP_DEBUG;
$o['zend_debug_build'] = (bool)ZEND_DEBUG_BUILD;
$o['zts'] = (int)PHP_ZTS;
$o['sapi'] = PHP_SAPI;
$o['extensions'] = get_loaded_extensions();
$o['has_opcache'] = function_exists('opcache_get_status');
$s = $o['has_opcache'] ? opcache_get_status(false) : false;
$o['jit'] = (is_array($s) && isset($s['jit'])) ? $s['jit'] : null;
echo json_encode($o);
'@
    Write-TextFile $checkPhp $checkSrc $false

    $rV = Invoke-Capture $phpExe '-n -v' $runEnv 120
    $rM = Invoke-Capture $phpExe ($extFlags + ' -m') $runEnv 120
    $rI = Invoke-Capture $phpExe '-n -i' $runEnv 120
    $rC = Invoke-Capture $phpExe ($extFlags + $jitFlags + ' ' + $checkPhp) $runEnv 120
    $phpV = $rV.Out.Trim()
    Write-Host $phpV
    $problems = New-Object System.Collections.Generic.List[string]
    if ($rV.ExitCode -ne 0) { $problems.Add('php -v exit code ' + $rV.ExitCode) }
    if ($rM.ExitCode -ne 0) { $problems.Add('php -m exit code ' + $rM.ExitCode + ': ' + $rM.Err.Trim()) }
    if ($rC.ExitCode -ne 0) { $problems.Add('check script exit code ' + $rC.ExitCode + ': ' + $rC.Err.Trim()) }

    $chk = $null
    try { $chk = $rC.Out | ConvertFrom-Json } catch { $problems.Add('check script printed no JSON: ' + $rC.Out + $rC.Err) }
    $phpI = [ordered]@{}
    foreach ($line in ($rI.Out -split "`r?`n")) {
        if ($line -match '^(Debug Build|Thread Safety|Zend Extension Build|PHP Extension Build|Zend Memory Manager|Zend Max Execution Timers|Zend Signal Handling|PHP Version|Compiler|Architecture) => (.*)$') {
            $phpI[$Matches[1]] = $Matches[2].Trim()
        }
    }

    $jitOn = $false
    if ($null -ne $chk) {
        if ($chk.version -ne $Version) { $problems.Add('php reports version ' + $chk.version + ', expected ' + $Version) }
        $wantZts = 0
        if ($Ts -eq 'ts') { $wantZts = 1 }
        if ([int]$chk.zts -ne $wantZts) { $problems.Add('PHP_ZTS is ' + $chk.zts + ', expected ' + $wantZts) }
        # an asan build is a debug build as well (--enable-sanitizer implies it on 8.5 and later)
        if (($Variant -eq 'debug') -or ($Variant -eq 'asan')) {
            if ([int]$chk.php_debug -ne 1) { $problems.Add('PHP_DEBUG is ' + $chk.php_debug + ', expected 1') }
            if ($phpV -notmatch 'DEBUG') { $problems.Add('php -v does not show DEBUG') }
        }
        $wantTag = 'NTS'
        if ($Ts -eq 'ts') { $wantTag = 'ZTS' }
        if ($phpV -notmatch ('\b' + $wantTag + '\b')) { $problems.Add('php -v does not show ' + $wantTag) }
        $exts = @($chk.extensions)
        if ($exts -notcontains 'zend_test') { $problems.Add('zend_test is not loaded') }
        if ((-not $NoDeps) -and ($exts -notcontains 'gmp')) { $problems.Add('gmp is not loaded') }
        if (-not [bool]$chk.has_opcache) { $problems.Add('opcache is not available') }
        if (($null -ne $chk.jit) -and ($chk.jit.PSObject.Properties.Name -contains 'on')) { $jitOn = [bool]$chk.jit.on }
        if ($jitSwitch -and (-not $jitOn)) { Write-Step 'warning: the JIT switch was passed but opcache_get_status()[jit][on] is false' }
    }
    # an asan build must prove the sanitizer: the ASan runtime import and Debug Build => yes
    $asanImage = ''
    $asanDll = ''
    if ($Variant -eq 'asan') {
        $proof = Get-AsanProof $outDir $phpI
        foreach ($pr in $proof.Problems) { $problems.Add($pr) }
        $asanImage = $proof.Image
        $asanDll = $proof.Dll
        if ($asanDll) { Write-Step ('ASan proof: ' + $asanImage + ' imports ' + $asanDll + '; php -i: Debug Build => ' + $phpI['Debug Build']) }
    }
    if ($problems.Count -gt 0) {
        foreach ($pr in $problems) { Write-Host ('load check problem: ' + $pr) }
        throw 'load check failed'
    }
    Write-Step ('load check passed; JIT on (tracing probe): ' + $jitOn)

    # ----- what the devel files say about debug -----
    $develInfo = [ordered]@{}
    $phpizeJs = Join-Path $outDir 'devel\script\config.phpize.js'
    # Only 8.6+ (its script files may be read under the clean-room rules); older branches record ZTS/DEBUG from php.exe itself.
    if ((Test-Path -LiteralPath $phpizeJs) -and ([version]$Version -ge [version]'8.6.0')) {
        foreach ($line in (Get-Content -LiteralPath $phpizeJs)) {
            if ($line -match '^\s*var\s+(PHP_[A-Z_]+)\s*=\s*"([^"]*)"') { $develInfo[$Matches[1]] = $Matches[2] }
        }
    }

    # ----- build-info.json -----
    $swTotal.Stop()
    $info = [ordered]@{
        script                = 'build-php-windows.ps1'
        script_sha256         = $scriptSha
        version               = $Version
        branch                = $branch
        ts                    = $Ts
        variant               = $Variant
        starter               = $Starter
        vcvars                = $VcVars
        toolset_version       = $toolsetVersion
        compiler              = $clBanner
        crt                   = $Crt
        no_deps               = [bool]$NoDeps
        configure_args        = $finalArgs
        opcache_mode          = $opcacheMode
        opcache_jit_switch    = $jitSwitch
        php_v                 = $phpV
        php_debug             = [int]$chk.php_debug
        zend_debug_build      = [bool]$chk.zend_debug_build
        php_i                 = $phpI
        asan_import_image     = $asanImage
        asan_import_dll       = $asanDll
        loaded_extensions     = @($chk.extensions)
        jit_on_with_tracing   = $jitOn
        devel_config_phpize   = $develInfo
        duration_seconds      = [math]::Round($swTotal.Elapsed.TotalSeconds, 1)
        cache_key             = $cacheKey
        built_utc             = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
    $json = $info | ConvertTo-Json -Depth 6
    Write-TextFile (Join-Path $outDir 'build-info.json') $json $false

    Write-Step ('done in ' + $info.duration_seconds + ' s; prefix: ' + $outDir)
    Write-Host ('CACHE_KEY=' + $cacheKey)
    if ($env:GITHUB_OUTPUT) {
        [System.IO.File]::AppendAllText($env:GITHUB_OUTPUT, ('cache-key=' + $cacheKey + "`n"))
    }
    exit 0
}
catch {
    Write-Host ('[build-php-windows] FAILED: ' + $_.Exception.Message)
    exit 1
}
