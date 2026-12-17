# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: none
# References: windows.php.net releases.json layout (public); php-sdk-binary-tools documentation (public)
#
# Fetch official PHP builds for Windows into a local cache directory and prove
# that every file matches its published sha256. Nothing downloaded is executed.
#
# The default list is the set of supported builds: 8.4.28, 8.5.13 and 8.6.0. PHP 8.3 is not
# supported, but this script can still fetch it (an exact 8.3.x version, or -PreFix 8.3.x) for
# the checks that show the module refuses to load there.
#
# Layout under -CacheDir:
#   dl\<file>\<file>        verified downloads (one new directory per file)
#   php\<ver>-<nts|ts>\     extracted PHP builds, devel\ the devel packs,
#   debug\<ver>-<mode>\     optional debug packs, src\ the source zips (not extracted),
#   runtests\<ver>\         run-tests.php of the matching php-src tag (trust on first use),
#   manifest.json           every URL, path, sha256 and verification mode.
# Every extracted directory carries a marker .np-fetch.json; re-running with the
# same inputs is idempotent, and a non-empty directory without a matching marker
# is refused.
#
# Works in Windows PowerShell 5.1 and PowerShell 7. ASCII only.

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$CacheDir,
    # Exact versions (8.x.y) or branches (8.x = the version the live file lists now); "none" = no regular builds.
    # The default is the supported set (8.4 from 8.4.28, 8.5 from 8.5.13, 8.6); older branches work too.
    [string[]]$Versions = @('8.4.28', '8.5.13', '8.6.0'),
    [string[]]$Ts = @('nts', 'ts'),
    # Archived builds from before a fix: NTS only, php zip and devel pack.
    [string[]]$PreFix = @(),
    [switch]$WithSource,
    [switch]$WithDebugPack,
    [string]$SeedDir = '',
    # Local snapshot of releases.json; preferred over the live file.
    [string]$ReleasesJson = '',
    # Where the live file is read from (a failed read is only a warning when the snapshot covers the version).
    [string]$ReleasesUrl = 'https://windows.php.net/downloads/releases/releases.json'
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$script:UserAgent = 'fetch-php-windows/1'
$script:BaseUrl = 'https://downloads.php.net/~windows/releases'
$script:ArchiveUrl = 'https://downloads.php.net/~windows/releases/archives'
$script:RunTestsUrl = 'https://raw.githubusercontent.com/php/php-src'
$script:MarkerName = '.np-fetch.json'
$script:Counters = @{ fetched = 0; skipped = 0 }

# ---------------------------------------------------------------- helpers

function Write-Step([string]$Text) { Write-Host $Text }

function Get-UtcStamp {
    return (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ', [System.Globalization.CultureInfo]::InvariantCulture)
}

function Resolve-FullPath([string]$Path) {
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
}

# Accepts arrays and strings holding comma/semicolon/space separated items
# (powershell.exe -File passes "a,b" as one string).
function Split-List($Items) {
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($item in @($Items)) {
        if ($null -eq $item) { continue }
        foreach ($part in ([string]$item -split '[,;\s]+')) {
            if ($part -ne '') { $out.Add($part) }
        }
    }
    return , $out.ToArray()
}

function Get-Prop($Obj, [string]$Name) {
    if ($null -eq $Obj) { return $null }
    $p = $Obj.PSObject.Properties[$Name]
    if ($null -eq $p) { return $null }
    return $p.Value
}

function Read-JsonFile([string]$Path) {
    $text = [System.IO.File]::ReadAllText($Path)
    return ($text | ConvertFrom-Json)
}

function Write-TextNoBom([string]$Path, [string]$Text) {
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-HttpCode($ErrRec) {
    try {
        $r = $ErrRec.Exception.Response
        if ($null -ne $r) { return [int]$r.StatusCode }
    } catch { }
    return 0
}

function Test-DirEmpty([string]$Dir) {
    if (-not (Test-Path -LiteralPath $Dir)) { return $true }
    return (@(Get-ChildItem -LiteralPath $Dir -Force).Count -eq 0)
}

function New-Dir([string]$Dir) {
    if (-not (Test-Path -LiteralPath $Dir)) {
        New-Item -ItemType Directory -Path $Dir -Force | Out-Null
    }
}

function Invoke-Download([string]$Url, [string]$Dest) {
    $attempt = 0
    while ($true) {
        $attempt++
        try {
            if (Test-Path -LiteralPath $Dest) { Remove-Item -LiteralPath $Dest -Force }
            Invoke-WebRequest -Uri $Url -OutFile $Dest -UseBasicParsing -UserAgent $script:UserAgent -TimeoutSec 900 | Out-Null
            return
        } catch {
            $code = Get-HttpCode $_
            if ($code -eq 404 -or $attempt -ge 3) { throw }
            Write-Warning ("download attempt {0} of {1} failed ({2}); retrying" -f $attempt, $Url, $_.Exception.Message)
            Start-Sleep -Seconds (2 * $attempt)
        }
    }
}

# Try the locations in order; a 404 moves on to the next one (once), anything else is fatal.
function Save-Url([string[]]$Urls, [string]$Dest) {
    for ($i = 0; $i -lt $Urls.Count; $i++) {
        try {
            Invoke-Download $Urls[$i] $Dest
            return $Urls[$i]
        } catch {
            $code = Get-HttpCode $_
            if ($code -eq 404 -and $i -lt ($Urls.Count - 1)) {
                Write-Step ("  404 at {0}; trying {1}" -f $Urls[$i], $Urls[$i + 1])
                continue
            }
            throw
        }
    }
}

function Read-LiveReleases([string]$Url) {
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -UserAgent $script:UserAgent -TimeoutSec 60
            $text = $r.Content
            if ($text -is [byte[]]) { $text = [System.Text.Encoding]::UTF8.GetString($text) }
            return ($text | ConvertFrom-Json)
        } catch {
            if ($attempt -lt 3 -and (Get-HttpCode $_) -ne 404) { Start-Sleep -Seconds (2 * $attempt); continue }
            Write-Warning ("live releases file unavailable ({0}): {1}" -f $Url, $_.Exception.Message)
            return $null
        }
    }
    return $null
}

# ---------------------------------------------------------------- release indexes

# Maps "8.6.0" -> entry, and "8.6" -> entry (branch), for one releases.json document.
function New-ReleaseIndex($Json, [string]$Origin) {
    $byVersion = @{}
    $byBranch = @{}
    foreach ($p in $Json.PSObject.Properties) {
        $ver = Get-Prop $p.Value 'version'
        if ($ver) {
            $entry = [pscustomobject]@{ Branch = $p.Name; Version = [string]$ver; Data = $p.Value; Origin = $Origin }
            $byVersion[[string]$ver] = $entry
            $byBranch[$p.Name] = $entry
        }
    }
    return [pscustomobject]@{ ByVersion = $byVersion; ByBranch = $byBranch }
}

# Returns @{ File; Sha256 } for kind php|devel|debug|src of one release entry, or $null.
function Get-ReleaseFile($Entry, [string]$Kind, [string]$Mode) {
    if ($null -eq $Entry) { return $null }
    $slot = $null
    if ($Kind -eq 'src') {
        $slot = Get-Prop $Entry.Data 'source'
    } else {
        $best = $null
        $bestN = -1
        foreach ($p in $Entry.Data.PSObject.Properties) {
            if ($p.Name -match '^(nts|ts)-v[cs](\d+)-x64$') {
                $m = $Matches[1]
                $n = [int]$Matches[2]
                if ($m -eq $Mode -and $n -gt $bestN) { $best = $p.Value; $bestN = $n }
            }
        }
        if ($null -eq $best) { return $null }
        $field = @{ php = 'zip'; devel = 'devel_pack'; debug = 'debug_pack' }[$Kind]
        $slot = Get-Prop $best $field
    }
    if ($null -eq $slot) { return $null }
    $file = Get-Prop $slot 'path'
    $hash = Get-Prop $slot 'sha256'
    if (-not $file -or -not $hash) { return $null }
    return [pscustomobject]@{ File = [string]$file; Sha256 = ([string]$hash).ToLowerInvariant() }
}

# Published sha256 list next to the archived files (absent today; consulted before trust on first use).
function Get-ArchiveHashList {
    $map = @{}
    try {
        $r = Invoke-WebRequest -Uri ($script:ArchiveUrl + '/sha256sum.txt') -UseBasicParsing -UserAgent $script:UserAgent -TimeoutSec 60
        $text = $r.Content
        if ($text -is [byte[]]) { $text = [System.Text.Encoding]::UTF8.GetString($text) }
        foreach ($line in ($text -split "`n")) {
            if ($line -match '^([0-9A-Fa-f]{64})\s+\*?(\S+)\s*$') { $map[$Matches[2]] = $Matches[1].ToLowerInvariant() }
        }
    } catch {
        if ((Get-HttpCode $_) -ne 404) { Write-Warning ("archive sha256 list unreadable: {0}" -f $_.Exception.Message) }
    }
    return $map
}

# The php zips in the archive carry an SPDX SBOM next to them that lists the zip's sha256.
function Get-SbomHash([string]$File) {
    foreach ($base in @($script:ArchiveUrl, $script:BaseUrl)) {
        try {
            $r = Invoke-WebRequest -Uri ('{0}/{1}.spdx.json' -f $base, $File) -UseBasicParsing -UserAgent $script:UserAgent -TimeoutSec 120
            $text = $r.Content
            if ($text -is [byte[]]) { $text = [System.Text.Encoding]::UTF8.GetString($text) }
            $doc = $text | ConvertFrom-Json
            foreach ($pkg in @(Get-Prop $doc 'packages')) {
                if ((Get-Prop $pkg 'packageFileName') -eq $File) {
                    foreach ($c in @(Get-Prop $pkg 'checksums')) {
                        if ((Get-Prop $c 'algorithm') -eq 'SHA256') { return ([string](Get-Prop $c 'checksumValue')).ToLowerInvariant() }
                    }
                }
            }
        } catch {
            if ((Get-HttpCode $_) -ne 404) { Write-Warning ("SBOM for {0} unreadable: {1}" -f $File, $_.Exception.Message) }
        }
    }
    return $null
}

# The CRT generation of the official file names. 8.3 stays in the table only so that an unsupported
# 8.3 build can be fetched for a refusal check.
function Get-DefaultCrt([string]$Version) {
    $branch = ($Version -split '\.')[0..1] -join '.'
    $map = @{ '8.3' = 'vs16'; '8.4' = 'vs17'; '8.5' = 'vs17'; '8.6' = 'vs18' }
    if (-not $map.ContainsKey($branch)) { throw "no default CRT known for PHP $Version" }
    return $map[$branch]
}

function New-FileName([string]$Kind, [string]$Version, [string]$Mode) {
    if ($Kind -eq 'src') { return "php-$Version-src.zip" }
    $crt = Get-DefaultCrt $Version
    $nts = ''
    if ($Mode -eq 'nts') { $nts = '-nts' }
    switch ($Kind) {
        'php'   { return "php-$Version$nts-Win32-$crt-x64.zip" }
        'devel' { return "php-devel-pack-$Version$nts-Win32-$crt-x64.zip" }
        'debug' { return "php-debug-pack-$Version$nts-Win32-$crt-x64.zip" }
    }
    throw "unknown kind $Kind"
}

# ---------------------------------------------------------------- manifest

$script:Manifest = [ordered]@{}

function Import-Manifest {
    if (-not (Test-Path -LiteralPath $script:ManifestPath)) { return }
    $doc = Read-JsonFile $script:ManifestPath
    $entries = Get-Prop $doc 'entries'
    if ($null -eq $entries) { return }
    foreach ($p in $entries.PSObject.Properties) {
        $h = [ordered]@{}
        foreach ($q in $p.Value.PSObject.Properties) {
            $v = $q.Value
            # PowerShell 7 turns ISO date strings into DateTime objects; keep them as the text they were.
            if ($v -is [datetime]) { $v = $v.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ', [System.Globalization.CultureInfo]::InvariantCulture) }
            $h[$q.Name] = $v
        }
        $script:Manifest[$p.Name] = $h
    }
}

function Save-Manifest {
    $sorted = [ordered]@{}
    foreach ($k in ($script:Manifest.Keys | Sort-Object)) { $sorted[$k] = $script:Manifest[$k] }
    $doc = [ordered]@{
        schema  = 1
        updated = (Get-UtcStamp)
        entries = $sorted
    }
    $tmp = $script:ManifestPath + '.tmp'
    Write-TextNoBom $tmp ($doc | ConvertTo-Json -Depth 6)
    Move-Item -LiteralPath $tmp -Destination $script:ManifestPath -Force
}

function Add-ManifestEntry([string]$Key, $Item, [string]$Url, [string]$Path, [string]$Sha256, [string]$Verification, [string]$Origin) {
    $script:Manifest[$Key] = [ordered]@{
        kind         = $Item.Kind
        version      = $Item.Version
        requested    = $Item.Requested
        ts           = $Item.Mode
        file         = $Item.File
        url          = $Url
        path         = $Path
        sha256       = $Sha256
        verification = $Verification
        hash_source  = $Item.HashVia
        origin       = $Origin
        fetched_utc  = (Get-UtcStamp)
    }
    Save-Manifest
}

# On a skip, keep the entry written when the file was first fetched (url, origin, time).
function Add-OrKeepManifestEntry([string]$Key, $Item, [string]$Url, [string]$Path, [string]$Sha256, [string]$Verification, [string]$Origin) {
    if ($script:Manifest.Contains($Key)) {
        $e = $script:Manifest[$Key]
        if ($e['sha256'] -eq $Sha256 -and $e['file'] -eq $Item.File -and $e['path'] -eq $Path) { return }
    }
    Add-ManifestEntry $Key $Item $Url $Path $Sha256 $Verification $Origin
}

# A trust-on-first-use hash recorded earlier must never change.
function Assert-TofuStable([string]$File, [string]$Sha256) {
    foreach ($k in $script:Manifest.Keys) {
        $e = $script:Manifest[$k]
        if ($e['file'] -eq $File -and $e['verification'] -eq 'tofu' -and $e['sha256'] -ne $Sha256) {
            throw ("{0}: sha256 {1} differs from the hash {2} recorded on first use" -f $File, $Sha256, $e['sha256'])
        }
    }
}

# ---------------------------------------------------------------- archives

function Read-Marker([string]$Dir) {
    $p = Join-Path $Dir $script:MarkerName
    if (-not (Test-Path -LiteralPath $p)) { return $null }
    try { return (Read-JsonFile $p) } catch { return $null }
}

function Write-Marker([string]$Dir, [string]$Zip, [string]$Sha256, [string]$Source) {
    $m = [ordered]@{ zip = $Zip; sha256 = $Sha256; source = $Source }
    Write-TextNoBom (Join-Path $Dir $script:MarkerName) ($m | ConvertTo-Json -Compress)
}

# Extract with an explicit containment check on every entry (no entry may leave the target).
function Expand-ZipSafe([string]$Zip, [string]$Dest) {
    $root = [System.IO.Path]::GetFullPath($Dest).TrimEnd('\') + '\'
    $za = [System.IO.Compression.ZipFile]::OpenRead($Zip)
    try {
        foreach ($e in $za.Entries) {
            $rel = $e.FullName.Replace('/', '\')
            $full = [System.IO.Path]::GetFullPath([System.IO.Path]::Combine($root, $rel))
            if (-not $full.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw ("zip entry escapes the target directory: {0}" -f $e.FullName)
            }
            if ($e.FullName.EndsWith('/') -or $e.FullName.EndsWith('\')) {
                New-Dir $full
                continue
            }
            New-Dir ([System.IO.Path]::GetDirectoryName($full))
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $full, $true)
        }
    } finally {
        $za.Dispose()
    }
}

# Extract into a staging dir, flatten a single top-level folder, then move into place.
function Expand-ToTarget([string]$Zip, [string]$Target) {
    $stage = Join-Path $script:TmpRoot ([guid]::NewGuid().ToString('N').Substring(0, 10))
    New-Dir $stage
    try {
        Expand-ZipSafe $Zip $stage
        $top = @(Get-ChildItem -LiteralPath $stage -Force)
        $src = $stage
        if ($top.Count -eq 1 -and $top[0].PSIsContainer) { $src = $top[0].FullName }
        New-Dir (Split-Path -Parent $Target)
        if (Test-Path -LiteralPath $Target) { Remove-Item -LiteralPath $Target -Recurse -Force }
        Move-Item -LiteralPath $src -Destination $Target
    } finally {
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
    }
}

# Return the verified zip under dl\<file>\, taking it from the seed dir or the network.
function Get-VerifiedZip($Item) {
    $dlDir = Join-Path $script:DlRoot $Item.File
    $dlFile = Join-Path $dlDir $Item.File
    $expected = $Item.Sha256

    if (Test-Path -LiteralPath $dlFile) {
        $h = Get-Sha256 $dlFile
        if ($expected) {
            if ($h -ne $expected) {
                throw ("SHA256 MISMATCH: cached {0} is {1}, expected {2} (from the {3} hash source)" -f $dlFile, $h, $expected, $Item.HashVia)
            }
            return [pscustomobject]@{ Path = $dlFile; Sha256 = $h; Verification = $Item.HashSource; Origin = 'cached'; Url = $Item.Urls[0] }
        }
        Assert-TofuStable $Item.File $h
        return [pscustomobject]@{ Path = $dlFile; Sha256 = $h; Verification = 'tofu'; Origin = 'cached'; Url = $Item.Urls[0] }
    }

    New-Dir $dlDir
    foreach ($leftover in @(Get-ChildItem -LiteralPath $dlDir -Force)) {
        if ($leftover.Name -like '*.part') { Remove-Item -LiteralPath $leftover.FullName -Force }
        else { throw ("dl directory {0} is not empty: {1}" -f $dlDir, $leftover.Name) }
    }

    if ($expected -and $script:SeedDirFull) {
        $sp = Join-Path $script:SeedDirFull $Item.File
        if (Test-Path -LiteralPath $sp) {
            $sh = Get-Sha256 $sp
            if ($sh -eq $expected) {
                Copy-Item -LiteralPath $sp -Destination ($dlFile + '.part')
                Move-Item -LiteralPath ($dlFile + '.part') -Destination $dlFile
                Write-Step ("  seed  {0} (sha256 matches the {1} hash)" -f $Item.File, $Item.HashVia)
                return [pscustomobject]@{ Path = $dlFile; Sha256 = $sh; Verification = 'seed'; Origin = 'seed'; Url = $Item.Urls[0] }
            }
            Write-Warning ("seed copy of {0} ignored: sha256 {1} does not match {2}" -f $Item.File, $sh, $expected)
        }
    }

    $part = $dlFile + '.part'
    Write-Step ("  fetch {0}" -f $Item.File)
    $usedUrl = Save-Url $Item.Urls $part
    $h = Get-Sha256 $part
    if ($expected) {
        if ($h -ne $expected) {
            Remove-Item -LiteralPath $part -Force
            throw ("SHA256 MISMATCH: {0} downloaded from {1} is {2}, expected {3} (from the {4} hash source)" -f $Item.File, $usedUrl, $h, $expected, $Item.HashVia)
        }
        Move-Item -LiteralPath $part -Destination $dlFile
        return [pscustomobject]@{ Path = $dlFile; Sha256 = $h; Verification = $Item.HashSource; Origin = 'download'; Url = $usedUrl }
    }
    try { Assert-TofuStable $Item.File $h } catch { Remove-Item -LiteralPath $part -Force; throw }
    Move-Item -LiteralPath $part -Destination $dlFile
    Write-Warning ("{0}: no published sha256 exists for this file; recorded the computed {1} (trust on first use)" -f $Item.File, $h)
    return [pscustomobject]@{ Path = $dlFile; Sha256 = $h; Verification = 'tofu'; Origin = 'download'; Url = $usedUrl }
}

function Invoke-ArchiveItem($Item) {
    $target = $Item.Target
    $key = '{0}:{1}-{2}' -f $Item.Kind, $Item.Version, $Item.Mode

    if (-not (Test-DirEmpty $target)) {
        $m = Read-Marker $target
        $ok = $false
        if ($null -ne $m -and (Get-Prop $m 'zip') -eq $Item.File) {
            $msha = [string](Get-Prop $m 'sha256')
            if ($Item.Sha256) { $ok = ($msha.ToLowerInvariant() -eq $Item.Sha256) }
            else { $ok = ((Get-Prop $m 'source') -eq 'tofu') }
        }
        if (-not $ok) {
            throw ("refusing {0}: it is not empty and its marker does not name {1} with the expected sha256" -f $target, $Item.File)
        }
        Write-Step ("  skip  {0} (marker names {1})" -f $target, $Item.File)
        $script:Counters.skipped++
        $msource = [string](Get-Prop $m 'source')
        $msha = ([string](Get-Prop $m 'sha256')).ToLowerInvariant()
        if ($msource -eq 'tofu' -and $Item.Sha256 -and $Item.HashSource -ne 'tofu') {
            # The hash recorded on first use has since been confirmed by a published one.
            Write-Marker $target $Item.File $msha $Item.HashSource
            $msource = $Item.HashSource
            Write-Step ("        marker upgraded: sha256 confirmed by the {0} hash" -f $Item.HashVia)
            Add-ManifestEntry $key $Item $Item.Urls[0] $target $msha $msource 'marker'
            return
        }
        Add-OrKeepManifestEntry $key $Item $Item.Urls[0] $target $msha $msource 'marker'
        return
    }

    $zip = Get-VerifiedZip $Item
    Expand-ToTarget $zip.Path $target
    Write-Marker $target $Item.File $zip.Sha256 $zip.Verification
    Write-Step ("  ok    {0} -> {1}" -f $Item.File, $target)
    $script:Counters.fetched++
    Add-ManifestEntry $key $Item $zip.Url $target $zip.Sha256 $zip.Verification $zip.Origin
}

function Invoke-SourceItem($Item) {
    $dest = $Item.Target
    $key = 'src:{0}' -f $Item.File
    if (Test-Path -LiteralPath $dest) {
        $h = Get-Sha256 $dest
        if ($h -ne $Item.Sha256) {
            throw ("refusing {0}: sha256 {1} does not match the expected {2}" -f $dest, $h, $Item.Sha256)
        }
        Write-Step ("  skip  {0} (already present, sha256 matches)" -f $dest)
        $script:Counters.skipped++
        Add-OrKeepManifestEntry $key $Item $Item.Urls[0] $dest $h $Item.HashSource 'present'
        return
    }
    $zip = Get-VerifiedZip $Item
    New-Dir (Split-Path -Parent $dest)
    Copy-Item -LiteralPath $zip.Path -Destination $dest
    Write-Step ("  ok    {0} -> {1}" -f $Item.File, $dest)
    $script:Counters.fetched++
    Add-ManifestEntry $key $Item $zip.Url $dest $zip.Sha256 $zip.Verification $zip.Origin
}

# run-tests.php of the php-src tag; no published hash exists, so trust on first use.
function Invoke-RunTestsItem($Item) {
    $dir = Join-Path $script:RunTestsRoot $Item.Version
    $dest = Join-Path $dir 'run-tests.php'
    $key = 'runtests:{0}' -f $Item.Version
    $url = '{0}/php-{1}/run-tests.php' -f $script:RunTestsUrl, $Item.Version
    $Item | Add-Member -NotePropertyName File -NotePropertyValue 'run-tests.php' -Force
    $Item | Add-Member -NotePropertyName HashSource -NotePropertyValue 'tofu' -Force
    $Item | Add-Member -NotePropertyName HashVia -NotePropertyValue 'none' -Force

    if (Test-Path -LiteralPath $dest) {
        $h = Get-Sha256 $dest
        if (-not $script:Manifest.Contains($key)) {
            throw ("refusing {0}: it exists but is not recorded in the manifest" -f $dest)
        }
        if ([string]$script:Manifest[$key]['sha256'] -ne $h) {
            throw ("refusing {0}: sha256 {1} differs from the first-use hash {2}" -f $dest, $h, $script:Manifest[$key]['sha256'])
        }
        Write-Step ("  skip  {0} (matches the first-use hash)" -f $dest)
        $script:Counters.skipped++
        Add-OrKeepManifestEntry $key $Item $url $dest $h 'tofu' 'present'
        return
    }
    if (-not (Test-DirEmpty $dir)) { throw ("refusing {0}: not empty and run-tests.php is missing" -f $dir) }
    New-Dir $dir
    $part = $dest + '.part'
    Write-Step ("  fetch run-tests.php for php-{0}" -f $Item.Version)
    Invoke-Download $url $part
    $h = Get-Sha256 $part
    Move-Item -LiteralPath $part -Destination $dest
    Write-Warning ("run-tests.php {0}: no published hash; recorded {1} (trust on first use)" -f $Item.Version, $h)
    $script:Counters.fetched++
    Add-ManifestEntry $key $Item $url $dest $h 'tofu' 'download'
}

# ---------------------------------------------------------------- planning

function Get-HashInfo($Ctx, [string]$Kind, [string]$Mode, [bool]$AllowTofu) {
    $s = Get-ReleaseFile $Ctx.Snap $Kind $Mode
    $l = Get-ReleaseFile $Ctx.Live $Kind $Mode
    if ($null -ne $s -and $null -ne $l -and $s.File -eq $l.File -and $s.Sha256 -ne $l.Sha256) {
        throw ("hash conflict for {0}: snapshot lists {1}, the live file lists {2}" -f $s.File, $s.Sha256, $l.Sha256)
    }
    if ($null -ne $s) { return [pscustomobject]@{ File = $s.File; Sha256 = $s.Sha256; Source = 'snapshot'; Via = 'snapshot' } }
    if ($null -ne $l) { return [pscustomobject]@{ File = $l.File; Sha256 = $l.Sha256; Source = 'live'; Via = 'live' } }
    if (-not $AllowTofu) {
        throw ("no {0} file for PHP {1} ({2}) in the snapshot or the live file; refusing to guess a hash" -f $Kind, $Ctx.Version, $Mode)
    }
    # Archived builds: a published sha256 list, else the SBOM next to the php zip, else trust on first use.
    $name = New-FileName $Kind $Ctx.Version $Mode
    if ($script:ArchiveHashes.ContainsKey($name)) {
        return [pscustomobject]@{ File = $name; Sha256 = $script:ArchiveHashes[$name]; Source = 'live'; Via = 'sha256sum' }
    }
    if ($Kind -eq 'php') {
        $sb = Get-SbomHash $name
        if ($sb) { return [pscustomobject]@{ File = $name; Sha256 = $sb; Source = 'live'; Via = 'sbom' } }
    }
    return [pscustomobject]@{ File = $name; Sha256 = $null; Source = 'tofu'; Via = 'none' }
}

function Resolve-Request([string]$Req, [bool]$AllowTofu) {
    $ver = $null
    if ($Req -match '^\d+\.\d+$') {
        if ($null -eq $script:Live) { throw ("branch entry {0} needs the live releases file, which could not be read" -f $Req) }
        if (-not $script:Live.ByBranch.ContainsKey($Req)) { throw ("the live file has no branch {0}" -f $Req) }
        $ver = $script:Live.ByBranch[$Req].Version
    } elseif ($Req -match '^\d+\.\d+\.\d+$') {
        $ver = $Req
    } else {
        throw ("bad version entry '{0}' (use 8.x.y or 8.x)" -f $Req)
    }
    $snap = $null
    $live = $null
    if ($null -ne $script:Snap -and $script:Snap.ByVersion.ContainsKey($ver)) { $snap = $script:Snap.ByVersion[$ver] }
    if ($null -ne $script:Live -and $script:Live.ByVersion.ContainsKey($ver)) { $live = $script:Live.ByVersion[$ver] }
    if ($null -eq $snap -and $null -eq $live -and -not $AllowTofu) {
        throw ("PHP {0} is in neither the snapshot nor the live file; refusing to guess a hash (archived pre-fix builds go in -PreFix)" -f $ver)
    }
    $src = 'not in the release files: archive SBOM / trust on first use'
    if ($null -ne $snap -and $null -ne $live) { $src = 'snapshot, cross-checked with live' }
    elseif ($null -ne $snap) { $src = 'snapshot' }
    elseif ($null -ne $live) { $src = 'live' }
    $loc = 'archives'
    if ($null -ne $live) { $loc = 'releases' }
    Write-Step ("resolve {0} -> PHP {1} (hashes: {2}; location: {3})" -f $Req, $ver, $src, $loc)
    return [pscustomobject]@{ Requested = $Req; Version = $ver; Snap = $snap; Live = $live; LiveListed = ($null -ne $live) }
}

function Get-Urls([string]$File, [bool]$LiveListed) {
    $main = '{0}/{1}' -f $script:BaseUrl, $File
    $arch = '{0}/{1}' -f $script:ArchiveUrl, $File
    if ($LiveListed) { return , @($main, $arch) }
    return , @($arch, $main)
}

function Add-PlanItem($Ctx, [string]$Kind, [string]$Mode, [bool]$AllowTofu) {
    $info = Get-HashInfo $Ctx $Kind $Mode $AllowTofu
    $target = $null
    switch ($Kind) {
        'php'   { $target = Join-Path $script:PhpRoot ('{0}-{1}' -f $Ctx.Version, $Mode) }
        'devel' { $target = Join-Path $script:DevelRoot ('{0}-{1}' -f $Ctx.Version, $Mode) }
        'debug' { $target = Join-Path $script:DebugRoot ('{0}-{1}' -f $Ctx.Version, $Mode) }
        'src'   { $target = Join-Path $script:SrcRoot $info.File }
    }
    $key = '{0}|{1}|{2}' -f $Kind, $Ctx.Version, $Mode
    if ($script:PlanKeys.ContainsKey($key)) { return }
    $script:PlanKeys[$key] = $true
    $script:Plan.Add([pscustomobject]@{
        Kind = $Kind; Version = $Ctx.Version; Requested = $Ctx.Requested; Mode = $Mode
        File = $info.File; Sha256 = $info.Sha256; HashSource = $info.Source; HashVia = $info.Via
        Urls = (Get-Urls $info.File $Ctx.LiveListed); Target = $target
    })
}

# ---------------------------------------------------------------- main

function Invoke-Main {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem

    # "none" stands for an empty list (an empty string cannot be passed through -File).
    $versionsRaw = Split-List $Versions
    $preFixRaw = Split-List $PreFix
    $versionList = @($versionsRaw | Where-Object { $_ -ne 'none' })
    $preFixList = @($preFixRaw | Where-Object { $_ -ne 'none' })
    $tsRaw = Split-List $Ts
    $tsList = @()
    foreach ($t in $tsRaw) {
        $t = $t.ToLowerInvariant()
        if ($t -ne 'nts' -and $t -ne 'ts') { throw ("bad -Ts value '{0}' (nts or ts)" -f $t) }
        $tsList += $t
    }
    if ($tsList.Count -eq 0 -and $versionList.Count -gt 0) { throw 'no -Ts mode given' }

    $cache = Resolve-FullPath $CacheDir
    New-Dir $cache
    $script:DlRoot = Join-Path $cache 'dl'
    $script:PhpRoot = Join-Path $cache 'php'
    $script:DevelRoot = Join-Path $cache 'devel'
    $script:DebugRoot = Join-Path $cache 'debug'
    $script:SrcRoot = Join-Path $cache 'src'
    $script:RunTestsRoot = Join-Path $cache 'runtests'
    $script:TmpRoot = Join-Path $cache 'tmp'
    $script:ManifestPath = Join-Path $cache 'manifest.json'
    New-Dir $script:DlRoot
    New-Dir $script:TmpRoot
    Import-Manifest

    $script:SeedDirFull = $null
    if ($SeedDir) {
        $script:SeedDirFull = Resolve-FullPath $SeedDir
        if (-not (Test-Path -LiteralPath $script:SeedDirFull -PathType Container)) {
            Write-Warning ("seed directory {0} does not exist; ignoring it" -f $script:SeedDirFull)
            $script:SeedDirFull = $null
        }
    }

    # Hash sources: snapshot first, live second.
    $script:Snap = $null
    if ($ReleasesJson) {
        $snapPath = Resolve-FullPath $ReleasesJson
        if (-not (Test-Path -LiteralPath $snapPath -PathType Leaf)) { throw ("snapshot not found: {0}" -f $snapPath) }
        $script:Snap = New-ReleaseIndex (Read-JsonFile $snapPath) 'snapshot'
        Write-Step ("snapshot: {0} ({1} versions)" -f $snapPath, $script:Snap.ByVersion.Count)
    }
    $liveJson = Read-LiveReleases $ReleasesUrl
    $script:Live = $null
    if ($null -ne $liveJson) {
        $script:Live = New-ReleaseIndex $liveJson 'live'
        Write-Step ("live file: {0} ({1} versions)" -f $ReleasesUrl, $script:Live.ByVersion.Count)
    }

    $script:ArchiveHashes = @{}
    if ($preFixList.Count -gt 0) { $script:ArchiveHashes = Get-ArchiveHashList }

    # Plan everything (and catch hash conflicts) before downloading anything.
    $script:Plan = New-Object System.Collections.Generic.List[object]
    $script:PlanKeys = @{}
    $runTestsFor = New-Object System.Collections.Generic.List[object]
    $seenVersions = @{}

    foreach ($req in $versionList) {
        $ctx = Resolve-Request $req $false
        foreach ($mode in $tsList) {
            Add-PlanItem $ctx 'php' $mode $false
            Add-PlanItem $ctx 'devel' $mode $false
            if ($WithDebugPack) { Add-PlanItem $ctx 'debug' $mode $false }
        }
        if ($WithSource) { Add-PlanItem $ctx 'src' '' $false }
        if (-not $seenVersions.ContainsKey($ctx.Version)) { $seenVersions[$ctx.Version] = $true; $runTestsFor.Add($ctx) }
    }
    foreach ($req in $preFixList) {
        $ctx = Resolve-Request $req $true
        Add-PlanItem $ctx 'php' 'nts' $true
        Add-PlanItem $ctx 'devel' 'nts' $true
        if (-not $seenVersions.ContainsKey($ctx.Version)) { $seenVersions[$ctx.Version] = $true; $runTestsFor.Add($ctx) }
    }

    Write-Step ("plan: {0} archives, {1} run-tests.php" -f $script:Plan.Count, $runTestsFor.Count)
    foreach ($item in $script:Plan) {
        Write-Step ("{0} {1} {2}" -f $item.Kind, $item.Version, $item.Mode)
        if ($item.Kind -eq 'src') { Invoke-SourceItem $item } else { Invoke-ArchiveItem $item }
    }
    foreach ($ctx in $runTestsFor) {
        Write-Step ("runtests {0}" -f $ctx.Version)
        $item = [pscustomobject]@{ Kind = 'runtests'; Version = $ctx.Version; Requested = $ctx.Requested; Mode = '' }
        Invoke-RunTestsItem $item
    }

    Save-Manifest
    Write-Step ("done: {0} fetched, {1} skipped; manifest {2}" -f $script:Counters.fetched, $script:Counters.skipped, $script:ManifestPath)
}

try {
    Invoke-Main
    exit 0
} catch {
    [Console]::Error.WriteLine('fetch-php-windows: ERROR: ' + $_.Exception.Message)
    exit 1
}
