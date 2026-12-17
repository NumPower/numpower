# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#toolsets
# References: LLVM project release assets (github.com/llvm/llvm-project/releases); bsdtar manual
#
# Install a pinned LLVM release for Windows x64 into a directory (CI helper).
#
# Usage: install-llvm.ps1 <version> <dir> [-Full]
#
#   <version>  a pinned release from the table below (currently only 23.1.7)
#   <dir>      install prefix; its bin\ holds clang.exe, clang-cl.exe, clang-tidy.exe, lld-link.exe
#   -Full      extract the whole archive (about 4 GB) instead of the CI subset
#
# The archive is downloaded from the official release page, its sha256 is compared
# with the value pinned below (computed from the downloaded asset), and only then
# unpacked. The install is cached by version: a marker file in <dir> names the
# version, asset, sha256 and profile, and a matching marker makes this script a
# no-op, so <dir> can be restored by actions/cache with the version in its key.
#
# Environment overrides (for offline tests): NP_LLVM_ARCHIVE (an already downloaded
# archive; it is still checked against the pinned hash), NP_LLVM_URL_BASE.
#
# Works in Windows PowerShell 5.1 and PowerShell 7. ASCII only.

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Version,
    [Parameter(Mandatory = $true, Position = 1)][string]$Dir,
    [switch]$Full
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# ---- pinned release assets ---------------------------------------------------------
# sha256 of the .tar.xz asset of release llvmorg-23.1.7, computed from the downloaded
# file (the digest shown on the release page agrees): 901266728 bytes.
$Pins = @{
    '23.1.7' = @{
        Asset  = 'clang+llvm-23.1.7-x86_64-pc-windows-msvc.tar.xz'
        Sha256 = '3e54d03209f260e806a303304766ce1c8451b931f846fbfb94938416c632eac0'
    }
}

# What goes into the CI subset (names are relative to the archive's top directory).
$SubsetPatterns = @(
    '*/bin/clang.exe', '*/bin/clang++.exe', '*/bin/clang-cl.exe', '*/bin/clang-cpp.exe',
    '*/bin/clang-tidy.exe', '*/bin/run-clang-tidy', '*/bin/clang-apply-replacements.exe',
    '*/bin/clang-extdef-mapping.exe', '*/bin/clang-format.exe', '*/bin/clang-scan-deps.exe',
    '*/bin/lld.exe', '*/bin/ld.lld.exe', '*/bin/ld64.lld.exe', '*/bin/lld-link.exe',
    '*/bin/llvm-ar.exe', '*/bin/llvm-ranlib.exe', '*/bin/llvm-lib.exe', '*/bin/llvm-dlltool.exe',
    '*/bin/llvm-nm.exe', '*/bin/llvm-objdump.exe', '*/bin/llvm-objcopy.exe', '*/bin/llvm-strip.exe',
    '*/bin/llvm-readobj.exe', '*/bin/llvm-readelf.exe', '*/bin/llvm-symbolizer.exe',
    '*/bin/llvm-addr2line.exe', '*/bin/llvm-cov.exe', '*/bin/llvm-profdata.exe',
    '*/bin/llvm-config.exe', '*/bin/llvm-cxxfilt.exe', '*/bin/llvm-size.exe',
    '*/bin/llvm-strings.exe', '*/bin/llvm-link.exe', '*/bin/llvm-as.exe', '*/bin/llvm-dis.exe',
    '*/bin/llvm-undname.exe', '*/bin/llvm-mt.exe', '*/bin/llvm-rc.exe', '*/bin/llvm-windres.exe',
    '*/bin/sancov.exe', '*/bin/scan-build', '*/bin/scan-build-py', '*/bin/scan-view',
    '*/bin/analyze-build', '*/bin/intercept-build',
    '*/lib/clang', '*/libexec', '*/share'
)

function Stop-Install([string]$Message) {
    throw ('install-llvm: ' + $Message)
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

try {
    if (-not $Pins.ContainsKey($Version)) {
        Stop-Install ("version {0} is not pinned in this script (add its asset hash first)" -f $Version)
    }
    $asset = $Pins[$Version].Asset
    $sha = $Pins[$Version].Sha256
    $profile = 'subset'
    if ($Full) { $profile = 'full' }

    $Dir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dir).TrimEnd('\')
    $marker = Join-Path $Dir '.np-llvm-install'
    $want = ('version={0} asset={1} sha256={2} profile={3}' -f $Version, $asset, $sha, $profile)
    $clang = Join-Path $Dir 'bin\clang.exe'

    # ---- cached? -------------------------------------------------------------------
    if ((Test-Path -LiteralPath $marker) -and (Test-Path -LiteralPath $clang)) {
        $have = (Get-Content -LiteralPath $marker -Raw).Trim()
        if ($have -eq $want) {
            $banner = (& $clang --version | Out-String)
            if ($banner -match ('clang version ' + [regex]::Escape($Version))) {
                Write-Host ('install-llvm: LLVM {0} ({1}) already installed in {2}' -f $Version, $profile, $Dir)
                exit 0
            }
        }
    }
    if ((Test-Path -LiteralPath $Dir) -and (@(Get-ChildItem -LiteralPath $Dir -Force).Count -gt 0)) {
        Stop-Install ("{0} exists, is not empty and holds no matching LLVM install" -f $Dir)
    }

    # ---- download and verify ---------------------------------------------------------
    $work = Join-Path ([System.IO.Path]::GetTempPath()) ('np-llvm-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $work | Out-Null
    try {
        $archive = $env:NP_LLVM_ARCHIVE
        if ([string]::IsNullOrEmpty($archive)) {
            $base = $env:NP_LLVM_URL_BASE
            if ([string]::IsNullOrEmpty($base)) {
                $base = 'https://github.com/llvm/llvm-project/releases/download/llvmorg-' + $Version
            }
            $url = $base.TrimEnd('/') + '/' + $asset
            $archive = Join-Path $work 'llvm.tar.xz'
            Write-Host ('install-llvm: downloading ' + $url)
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
            if ($curl) {
                & $curl.Source --fail --silent --show-error --location --retry 5 --retry-delay 10 --connect-timeout 30 --output $archive $url
                if ($LASTEXITCODE -ne 0) { Stop-Install ("download failed (curl exit {0})" -f $LASTEXITCODE) }
            } else {
                Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive
            }
        }
        if (-not (Test-Path -LiteralPath $archive)) { Stop-Install ('archive not found: ' + $archive) }

        $actual = Get-Sha256 $archive
        if ($actual -ne $sha) {
            Stop-Install ("sha256 mismatch for {0}: expected {1}, got {2}" -f $asset, $sha, $actual)
        }
        Write-Host ('install-llvm: sha256 verified (' + $sha + ')')

        # ---- unpack ----------------------------------------------------------------------
        # The system bsdtar reads .tar.xz itself; a GNU tar earlier on PATH may not.
        $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
        if (-not (Test-Path -LiteralPath $tar)) { Stop-Install ('bsdtar not found: ' + $tar) }
        $stage = $Dir + '.partial'
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
        New-Item -ItemType Directory -Path $stage | Out-Null

        $tarArgs = @('-xf', ('"' + $archive + '"'), '-C', ('"' + $stage + '"'), '--strip-components', '1')
        if (-not $Full) { $tarArgs += ($SubsetPatterns | ForEach-Object { '"' + $_ + '"' }) }
        $errFile = Join-Path $work 'tar.err'
        $proc = Start-Process -FilePath $tar -ArgumentList ($tarArgs -join ' ') -NoNewWindow -Wait -PassThru -RedirectStandardError $errFile
        # bsdtar complains about a pattern that matches nothing (a tool dropped from a
        # later release, say). Tolerate exactly that complaint and nothing else; the
        # clang check below catches a subset that lost something essential.
        $errLines = @()
        if (Test-Path -LiteralPath $errFile) { $errLines = @(Get-Content -LiteralPath $errFile | Where-Object { $_ -and ($_ -notmatch 'Not found in archive') }) }
        if ($errLines.Count -gt 0 -or $proc.ExitCode -gt 1 -or ($Full -and $proc.ExitCode -ne 0)) {
            Stop-Install ("tar failed with exit code {0}: {1}" -f $proc.ExitCode, ($errLines -join '; '))
        }

        $stagedClang = Join-Path $stage 'bin\clang.exe'
        if (-not (Test-Path -LiteralPath $stagedClang)) { Stop-Install 'clang.exe is missing after unpacking' }
        $banner = (& $stagedClang --version | Out-String)
        if ($banner -notmatch ('clang version ' + [regex]::Escape($Version))) {
            Remove-Item -LiteralPath $stage -Recurse -Force
            Stop-Install ("unpacked compiler does not report version {0}" -f $Version)
        }

        # The marker is written last, so a half-finished install is never trusted.
        Set-Content -LiteralPath (Join-Path $stage '.np-llvm-install') -Value $want -Encoding Ascii
        if (Test-Path -LiteralPath $Dir) { Remove-Item -LiteralPath $Dir -Force }
        $parent = Split-Path -Parent $Dir
        if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent | Out-Null }
        Move-Item -LiteralPath $stage -Destination $Dir
        Write-Host ('install-llvm: installed LLVM {0} ({1}) in {2}' -f $Version, $profile, $Dir)
        Write-Host (($banner -split "`n")[0].Trim())
    } finally {
        if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue }
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
