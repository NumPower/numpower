# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: none
# References: php-src run-tests.php command line (public); PHP manual: opcache.jit and opcache.cache_id; vswhere documentation (public)
#
# Run the phpt suite against one PHP build with the extension loaded, JIT off,
# tracing or function. Before the suite it proves (tools/ci/jit_assert.php) that
# the JIT state is really the requested one. The run fails when the runner exits
# non-zero, when the output reports leaks or borked tests, or when no test ran.
#
# With -Asan the MSVC AddressSanitizer runtime is put on PATH before the first
# php.exe starts (an ASan php.exe cannot even print its version without it). The
# runtime directory is the first of these that holds clang_rt.asan_dynamic-x86_64.dll:
#   1. the environment variable NP_ASAN_RUNTIME_DIR;
#   2. the directory of php.exe;
#   3. the toolset the PHP build used: toolset_version of build-info.json next to
#      php.exe, looked up as <Visual Studio>\VC\Tools\MSVC\<version>\bin\Hostx64\x64
#      in every Visual Studio instance that vswhere lists;
#   4. the highest MSVC version over all those instances;
#   5. the PATH entries, then VCToolsInstallDir.
#
# With opcache on, every run gets its own opcache shared-memory segment through a
# unique opcache.cache_id (process id, a counter and the start time), so runs on
# the same machine cannot attach to each other's segment. An opcache.cache_id given
# through -ExtraIni wins.
#
# With opcache on and the JIT on (tracing or function) the suite runs with one worker
# (run-tests -j1). On Windows the opcache segment is a named file mapping that exists
# only while some process uses it, and the process that creates it fills in its
# globals and JIT state after other processes may already be attached: with several
# test processes starting and ending all the time, one of them can read a segment that
# is not complete yet and die with an access violation and no output. One process at a
# time never overlaps, so the segment is created, filled and released by one process
# before the next one starts. -Jobs N replaces this choice (run-tests -jN); the other
# runs keep the default worker count of run-tests.php.
#
# -WithExt <name> makes a shared extension available to the tests (gmp, bcmath):
# nothing happens when the PHP has it built in, else it is loaded from -ExtDir;
# when neither works the run stops, so that a test cannot degrade into a silent skip.
#
# Exit codes: 0 pass; 1 the suite failed; 2 bad input; 3 the JIT check failed.
# Works in Windows PowerShell 5.1 and PowerShell 7. ASCII only.

[CmdletBinding()]
param(
    # php.exe of the build under test.
    [Parameter(Mandatory = $true)][string]$Php,
    # run-tests.php of the matching php-src tag.
    [Parameter(Mandatory = $true)][string]$RunTests,
    # Absolute path of the extension DLL.
    [Parameter(Mandatory = $true)][string]$Ext,
    # The PHP build's own ext directory (opcache for 8.3 and 8.4 is loaded from it).
    [Parameter(Mandatory = $true)][string]$ExtDir,
    [ValidateSet('off', 'tracing', 'function')][string]$Jit = 'off',
    [ValidateSet('on', 'off')][string]$Opcache = 'on',
    [switch]$Asan,
    # run-tests --repeat N (0 = off).
    [int]$Repeat = 0,
    # Files or directories; with -File several paths may be given as one comma or semicolon separated string.
    [string[]]$Tests = @('tests\phpt'),
    # Extra ini settings, one "key=value" per entry (separate several with ';' when using -File); each becomes -d key=value.
    [string[]]$ExtraIni = @(),
    # Shared extensions the tests need, by lower-case name (for example gmp): skipped when built in, else loaded
    # from -ExtDir; a name that can be neither way stops the run. With -File several names may be given as one
    # comma or semicolon separated string.
    [string[]]$WithExt = @(),
    # Receives *.diff and *.out of failed tests (default: out\phpt-report in the repository).
    [string]$ReportDir = '',
    # Test workers (run-tests -jN). 0 picks the default: 1 with opcache on and JIT tracing or function, the
    # default of run-tests.php otherwise.
    [int]$Jobs = 0
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$script:RunCounter = 0
$script:AsanDll = 'clang_rt.asan_dynamic-x86_64.dll'

function Write-Step([string]$Text) { Write-Host ('[run-phpt] ' + $Text) }

function Stop-Run([int]$Code, [string]$Message) {
    $ex = New-Object System.Exception $Message
    $ex.Data['code'] = $Code
    throw $ex
}

function Get-FullPath([string]$Path) {
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
}

# Run a native command, stream its output, return the exit code and the text.
function Invoke-Streaming([string]$Exe, [string[]]$ArgList, [bool]$Echo) {
    $lines = New-Object System.Collections.Generic.List[string]
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @ArgList 2>&1 | ForEach-Object {
            $s = "$_"
            $lines.Add($s)
            if ($Echo) { Write-Host $s }
        }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    return [pscustomobject]@{ ExitCode = $code; Output = ($lines -join "`n") }
}

# True when the directory holds the MSVC ASan runtime DLL.
function Test-AsanDir([string]$Dir) {
    if (-not $Dir) { return $false }
    try {
        return (Test-Path -LiteralPath (Join-Path $Dir $script:AsanDll) -PathType Leaf)
    } catch {
        return $false
    }
}

# Installation paths of every Visual Studio instance vswhere knows (empty when vswhere is not installed).
function Get-VsInstallPaths {
    $paths = New-Object System.Collections.Generic.List[string]
    $pf = ${env:ProgramFiles(x86)}
    if ($pf) {
        $vsw = Join-Path $pf 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path -LiteralPath $vsw) {
            foreach ($vs in @(& $vsw -nologo -all -prerelease -products '*' -property installationPath)) {
                $text = ([string]$vs).Trim()
                if ($text) { $paths.Add($text) }
            }
        }
    }
    return $paths.ToArray()
}

# Directory of the ASan runtime that fits the PHP build; see the file header for the order.
# Returns an object with Dir and Source, or $null when nothing holds the DLL.
function Find-AsanRuntimeDir([string]$PhpDir) {
    # 1. explicit choice of the caller
    if ($env:NP_ASAN_RUNTIME_DIR) {
        if (Test-AsanDir $env:NP_ASAN_RUNTIME_DIR) {
            return [pscustomobject]@{ Dir = $env:NP_ASAN_RUNTIME_DIR; Source = 'NP_ASAN_RUNTIME_DIR' }
        }
        Write-Step ("NP_ASAN_RUNTIME_DIR is set but {0} is not in it; looking further" -f $script:AsanDll)
    }

    # 2. next to php.exe
    if (Test-AsanDir $PhpDir) {
        return [pscustomobject]@{ Dir = $PhpDir; Source = 'the php.exe directory' }
    }

    $instances = @(Get-VsInstallPaths)

    # 3. the toolset the PHP build was made with
    $buildInfo = Join-Path $PhpDir 'build-info.json'
    if (Test-Path -LiteralPath $buildInfo -PathType Leaf) {
        $toolset = ''
        try {
            $info = [System.IO.File]::ReadAllText($buildInfo) | ConvertFrom-Json
            if ($info.PSObject.Properties['toolset_version']) { $toolset = ([string]$info.toolset_version).Trim() }
        } catch {
            Write-Step 'build-info.json next to php.exe is not readable JSON; ignored'
        }
        if ($toolset -match '^\d+\.\d+(\.\d+)*$') {
            foreach ($vs in $instances) {
                $d = Join-Path $vs ('VC\Tools\MSVC\' + $toolset + '\bin\Hostx64\x64')
                if (Test-AsanDir $d) {
                    return [pscustomobject]@{ Dir = $d; Source = ('build-info.json toolset_version ' + $toolset) }
                }
            }
            Write-Step ("toolset {0} of build-info.json has no ASan runtime in any Visual Studio instance; looking further" -f $toolset)
        }
    }

    # 4. the newest MSVC version over all instances (compared as versions, not as text, and not per instance)
    $best = ''
    $bestVer = $null
    foreach ($vs in $instances) {
        $msvc = Join-Path $vs 'VC\Tools\MSVC'
        if (-not (Test-Path -LiteralPath $msvc -PathType Container)) { continue }
        foreach ($dir in @(Get-ChildItem -LiteralPath $msvc -Directory)) {
            $ver = $null
            if (-not [version]::TryParse($dir.Name, [ref]$ver)) { continue }
            $d = Join-Path $dir.FullName 'bin\Hostx64\x64'
            if (-not (Test-AsanDir $d)) { continue }
            if (($null -eq $bestVer) -or ($ver -gt $bestVer)) { $best = $d; $bestVer = $ver }
        }
    }
    if ($best) {
        return [pscustomobject]@{ Dir = $best; Source = ('the newest installed MSVC toolset, ' + $bestVer.ToString()) }
    }

    # 5. what the calling shell already provides
    foreach ($p in ($env:PATH -split ';')) {
        if ($p -and (Test-AsanDir $p)) { return [pscustomobject]@{ Dir = $p; Source = 'PATH' } }
    }
    if ($env:VCToolsInstallDir) {
        $d = Join-Path $env:VCToolsInstallDir 'bin\Hostx64\x64'
        if (Test-AsanDir $d) { return [pscustomobject]@{ Dir = $d; Source = 'VCToolsInstallDir' } }
    }
    return $null
}

# A name that is unique among the runs on this machine: process id, a counter, the start time.
function New-CacheId {
    $script:RunCounter++
    return ('np{0}-{1}-{2}' -f $PID, $script:RunCounter, (Get-Date).ToString('yyMMddHHmmss'))
}

function Invoke-Run {
    $phpExe = Get-FullPath $Php
    $runTests = Get-FullPath $RunTests
    $ext = Get-FullPath $Ext
    $extDir = (Get-FullPath $ExtDir).TrimEnd('\')
    $repoRoot = Get-FullPath (Join-Path $PSScriptRoot '..\..')
    $jitAssert = Join-Path $PSScriptRoot 'jit_assert.php'

    if (-not (Test-Path -LiteralPath $phpExe -PathType Leaf)) { Stop-Run 2 ("php.exe not found: {0}" -f $phpExe) }
    if (-not (Test-Path -LiteralPath $runTests -PathType Leaf)) { Stop-Run 2 ("run-tests.php not found: {0}" -f $runTests) }
    if (-not (Test-Path -LiteralPath $ext -PathType Leaf)) { Stop-Run 2 ("extension DLL not found: {0}" -f $ext) }
    if (-not (Test-Path -LiteralPath $extDir -PathType Container)) { Stop-Run 2 ("extension directory not found: {0}" -f $extDir) }
    if (-not (Test-Path -LiteralPath $jitAssert -PathType Leaf)) { Stop-Run 2 ("jit_assert.php not found next to this script: {0}" -f $jitAssert) }
    if ($Opcache -eq 'off' -and $Jit -ne 'off') { Stop-Run 2 ("-Jit {0} needs -Opcache on" -f $Jit) }
    if ($Repeat -lt 0) { Stop-Run 2 '-Repeat must not be negative' }
    if ($Jobs -lt 0) { Stop-Run 2 '-Jobs must not be negative' }

    # Extensions the tests need: lower-case names only (they end up in a PHP code string and in an ini value).
    $withNames = New-Object System.Collections.Generic.List[string]
    foreach ($w in @($WithExt)) {
        foreach ($piece in ([string]$w -split '[,;]')) {
            $name = $piece.Trim()
            if (-not $name) { continue }
            if ($name -notmatch '^[a-z0-9_]+$') { Stop-Run 2 ("-WithExt needs a lower-case extension name (got: {0})" -f $name) }
            if (-not $withNames.Contains($name)) { $withNames.Add($name) }
        }
    }

    # Test paths: as given, else relative to the repository root.
    $testPaths = New-Object System.Collections.Generic.List[string]
    foreach ($t in @($Tests)) {
        foreach ($piece in ([string]$t -split '[,;]')) {
            if (-not $piece) { continue }
            $full = Get-FullPath $piece
            if (-not (Test-Path -LiteralPath $full)) {
                $alt = Join-Path $repoRoot $piece
                if (Test-Path -LiteralPath $alt) { $full = $alt }
            }
            if (-not (Test-Path -LiteralPath $full)) { Stop-Run 2 ("test path not found: {0}" -f $piece) }
            $testPaths.Add($full)
        }
    }
    if ($testPaths.Count -eq 0) { Stop-Run 2 'no test paths' }

    # ---- environment for the child processes. Saved and restored around everything that starts a php.exe, the
    # first probe included: the ASan runtime must be on PATH before any ASan php.exe starts.
    $envNames = @('REPORT_EXIT_STATUS', 'NO_INTERACTION', 'SKIP_ONLINE_TESTS', 'ZEND_DONT_UNLOAD_MODULES', 'PATH')
    $saved = @{}
    foreach ($n in $envNames) { $saved[$n] = [System.Environment]::GetEnvironmentVariable($n) }
    $started = Get-Date
    $runnerText = ''
    $runnerCode = 0
    $phpVersion = ''
    try {
        $env:REPORT_EXIT_STATUS = '1'
        $env:NO_INTERACTION = '1'
        $env:SKIP_ONLINE_TESTS = '1'
        if ($Asan) {
            $env:ZEND_DONT_UNLOAD_MODULES = '1'
            $asan = Find-AsanRuntimeDir (Split-Path -Parent $phpExe)
            if (-not $asan) { Stop-Run 2 ('cannot find {0} (start from a Visual Studio developer shell or set NP_ASAN_RUNTIME_DIR)' -f $script:AsanDll) }
            $env:PATH = $asan.Dir + ';' + $env:PATH
            Write-Step ("ASan runtime: {0}" -f $asan.Dir)
            Write-Step ("ASan runtime chosen by: {0}" -f $asan.Source)
        }

        # PHP version decides whether opcache is a zend_extension (8.3, 8.4) or built in (8.5+).
        $ver = Invoke-Streaming $phpExe @('-n', '-r', 'echo PHP_VERSION;') $false
        $phpVersion = $ver.Output.Trim()
        $vm = [regex]::Match($phpVersion, '^(\d+)\.(\d+)')
        if ($ver.ExitCode -ne 0 -or -not $vm.Success) { Stop-Run 2 ("cannot read the PHP version from {0}: {1}" -f $phpExe, $ver.Output) }
        $minor = [int]$vm.Groups[2].Value
        Write-Step ("PHP {0}, jit {1}, opcache {2}" -f $phpVersion, $Jit, $Opcache)

        # ---- ini arguments shared by jit_assert.php and the runner
        $ini = New-Object System.Collections.Generic.List[string]
        $ini.Add('-d'); $ini.Add('extension_dir=' + $extDir)
        # Extensions the tests need come before the extension under test. Built in is fine, else it must load.
        foreach ($name in $withNames) {
            $probe = "exit(extension_loaded('" + $name + "') ? 0 : 3);"
            $builtIn = Invoke-Streaming $phpExe @('-n', '-d', ('extension_dir=' + $extDir), '-r', $probe) $false
            if ($builtIn.ExitCode -eq 0) {
                Write-Step ("extension {0}: built in" -f $name)
                continue
            }
            $loaded = Invoke-Streaming $phpExe @('-n', '-d', ('extension_dir=' + $extDir), '-d', ('extension=' + $name), '-r', $probe) $false
            if ($loaded.ExitCode -ne 0 -or $loaded.Output.Trim()) {
                $why = ''
                if ($loaded.Output.Trim()) { $why = ': ' + $loaded.Output.Trim() }
                Stop-Run 2 ("extension {0} is neither built in nor loadable from {1}{2}" -f $name, $extDir, $why)
            }
            $ini.Add('-d'); $ini.Add('extension=' + $name)
            Write-Step ("extension {0}: loaded from {1}" -f $name, $extDir)
        }
        $ini.Add('-d'); $ini.Add('extension=' + $ext)

        # Extra ini entries ("-d " in front of an entry is accepted); an own opcache.cache_id of the caller wins.
        $extra = New-Object System.Collections.Generic.List[string]
        $ownCacheId = $false
        foreach ($e in @($ExtraIni)) {
            foreach ($piece in ([string]$e -split ';')) {
                $v = $piece.Trim()
                if (-not $v) { continue }
                if ($v.StartsWith('-d ')) { $v = $v.Substring(3).Trim() }
                if ($v -match '^opcache\.cache_id\s*=') { $ownCacheId = $true }
                $extra.Add($v)
            }
        }
        if ($Opcache -eq 'on') {
            $jitValue = @{ off = 'disable'; tracing = 'tracing'; function = 'function' }[$Jit]
            foreach ($kv in @('opcache.enable=1', 'opcache.enable_cli=1', 'opcache.file_update_protection=0', 'opcache.jit_buffer_size=64M', ('opcache.jit=' + $jitValue))) {
                $ini.Add('-d'); $ini.Add($kv)
            }
            if ($ownCacheId) {
                Write-Step 'opcache.cache_id: given through -ExtraIni'
            } else {
                $cacheId = New-CacheId
                $ini.Add('-d'); $ini.Add('opcache.cache_id=' + $cacheId)
                Write-Step ("opcache.cache_id={0}" -f $cacheId)
            }
            if ($minor -eq 3 -or $minor -eq 4) { $ini.Add('-d'); $ini.Add('zend_extension=opcache') }
        } else {
            $ini.Add('-d'); $ini.Add('opcache.enable_cli=0')
        }
        foreach ($v in $extra) { $ini.Add('-d'); $ini.Add($v) }

        # ---- 2. the JIT state must be what the label says
        $jitMode = $Jit
        if ($Opcache -eq 'off') { $jitMode = 'off' }
        $ja = Invoke-Streaming $phpExe (@('-n') + $ini.ToArray() + @($jitAssert, $jitMode)) $false
        Write-Step ("jit_assert {0}: exit {1}: {2}" -f $jitMode, $ja.ExitCode, $ja.Output.Trim())
        if ($ja.ExitCode -ne 0) {
            # Opcache logs why it turned the JIT off at a level that is hidden by default; ask once more, for this
            # check only (never for the suite), so that the reason is in the log.
            $why = Invoke-Streaming $phpExe (@('-n') + $ini.ToArray() + @('-d', 'opcache.log_verbosity_level=4', $jitAssert, $jitMode)) $false
            Write-Step ("jit_assert {0} again with opcache.log_verbosity_level=4: exit {1}: {2}" -f $jitMode, $why.ExitCode, $why.Output.Trim())
            Stop-Run 3 ("the JIT state is not '{0}'; refusing to run the suite" -f $jitMode)
        }

        # ---- 3. the suite
        $runArgs = New-Object System.Collections.Generic.List[string]
        foreach ($a in @('-n', $runTests, '-p', $phpExe, '-n')) { $runArgs.Add($a) }
        foreach ($a in $ini) { $runArgs.Add($a) }
        $runArgs.Add('-q'); $runArgs.Add('--show-diff')
        if ($Asan) { $runArgs.Add('--asan') }
        if ($Repeat -gt 0) { $runArgs.Add('--repeat'); $runArgs.Add([string]$Repeat) }
        $workers = $Jobs
        if ($workers -eq 0 -and $Opcache -eq 'on' -and $Jit -ne 'off') { $workers = 1 }
        if ($workers -gt 0) { $runArgs.Add('-j' + $workers); Write-Step ("test workers: {0}" -f $workers) }
        foreach ($t in $testPaths) { $runArgs.Add($t) }
        Write-Step ("running {0} test path(s)" -f $testPaths.Count)
        $run = Invoke-Streaming $phpExe $runArgs.ToArray() $true
        $runnerText = $run.Output
        $runnerCode = $run.ExitCode
    } finally {
        foreach ($n in $envNames) { [System.Environment]::SetEnvironmentVariable($n, $saved[$n]) }
    }

    # ---- 4. verdict
    $problems = New-Object System.Collections.Generic.List[string]
    if ($runnerCode -ne 0) { $problems.Add(('runner exit code {0}' -f $runnerCode)) }
    if ($runnerText -cmatch 'memory leaks detected|LEAKED') { $problems.Add('the output reports leaks (memory leaks detected / LEAKED)') }
    if ($runnerText -cmatch '(?m)^BORK\b|BORKED TEST SUMMARY|(?m)^Tests borked\s*:\s*[1-9]') { $problems.Add('a test was BORKed') }
    $ran = 0
    $sm = [regex]::Match($runnerText, '(?m)^Number of tests\s*:\s*(\d+)\s+(\d+)')
    if (-not $sm.Success) {
        if ($runnerText -match 'No tests found') { $problems.Add('zero tests ran (the runner found no tests)') }
        else { $problems.Add('no test summary in the runner output (it did not finish)') }
    } else {
        $ran = [int]$sm.Groups[2].Value
        if ($ran -eq 0) { $problems.Add('zero tests ran') }
    }

    # ---- 5. keep the evidence of failures
    $copied = 0
    if ($problems.Count -gt 0) {
        $rep = $ReportDir
        if (-not $rep) { $rep = Join-Path $repoRoot 'out\phpt-report' }
        $rep = Get-FullPath $rep
        New-Item -ItemType Directory -Path $rep -Force | Out-Null
        $cut = $started.AddSeconds(-2)
        foreach ($t in $testPaths) {
            $root = $t
            $files = @()
            if (Test-Path -LiteralPath $t -PathType Container) {
                $files = @(Get-ChildItem -LiteralPath $t -Recurse -File | Where-Object { ($_.Extension -eq '.diff' -or $_.Extension -eq '.out') -and $_.LastWriteTime -ge $cut })
            } else {
                $root = Split-Path -Parent $t
                $stem = [System.IO.Path]::Combine($root, [System.IO.Path]::GetFileNameWithoutExtension($t))
                foreach ($x in @('.diff', '.out')) {
                    if ((Test-Path -LiteralPath ($stem + $x)) -and ((Get-Item -LiteralPath ($stem + $x)).LastWriteTime -ge $cut)) { $files += Get-Item -LiteralPath ($stem + $x) }
                }
            }
            $rootFull = (Get-FullPath $root).TrimEnd('\') + '\'
            foreach ($f in $files) {
                $rel = $f.FullName.Substring($rootFull.Length)
                $dest = Join-Path (Join-Path $rep (Split-Path -Leaf $rootFull.TrimEnd('\'))) $rel
                New-Item -ItemType Directory -Path (Split-Path -Parent $dest) -Force | Out-Null
                Copy-Item -LiteralPath $f.FullName -Destination $dest -Force
                $copied++
            }
        }
        [System.IO.File]::WriteAllText((Join-Path $rep 'runner-output.txt'), $runnerText, (New-Object System.Text.UTF8Encoding($false)))
        Write-Step ("report: {0} ({1} diff/out file(s) copied)" -f $rep, $copied)
    }

    $summary = [ordered]@{
        result = $(if ($problems.Count -eq 0) { 'pass' } else { 'fail' })
        php = $phpVersion; jit = $Jit; opcache = $Opcache; asan = [bool]$Asan
        tests_run = $ran; runner_exit = $runnerCode
        problems = @($problems)
    }
    Write-Output ($summary | ConvertTo-Json -Depth 4 -Compress)
    if ($problems.Count -gt 0) { Stop-Run 1 ('the suite failed: ' + ($problems -join '; ')) }
}

$exitCode = 0
try {
    Invoke-Run
} catch {
    $exitCode = 1
    if ($_.Exception.Data.Contains('code')) { $exitCode = [int]$_.Exception.Data['code'] }
    [Console]::Error.WriteLine('run-phpt-windows: ERROR: ' + $_.Exception.Message)
}
exit $exitCode
