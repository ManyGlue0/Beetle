# Installs or updates Beetle for the current user:
#   irm https://raw.githubusercontent.com/ManyGlue0/Beetle/main/install.ps1 | iex
# It goes to %LOCALAPPDATA%\Programs\Beetle, which is added to your PATH. BEETLE_INSTALL names another folder and
# leaves the PATH alone, and BEETLE_VERSION names an older release, like v0.1.0.
& {
    $ErrorActionPreference = 'Stop'
    # Windows PowerShell is slow while it shows progress, and may not try TLS 1.2 by itself
    $ProgressPreference = 'SilentlyContinue'
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072

    $releases = if ($env:BEETLE_RELEASES) { $env:BEETLE_RELEASES } else { 'https://github.com/ManyGlue0/Beetle/releases' }
    $from = if ($env:BEETLE_VERSION) { "$releases/download/$env:BEETLE_VERSION" } else { "$releases/latest/download" }
    $own = Join-Path $env:LOCALAPPDATA 'Programs\Beetle'
    $folder = if ($env:BEETLE_INSTALL) { $env:BEETLE_INSTALL } else { $own }
    $folder = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($folder)
    $file = 'beetle-windows-x64.zip'

    # beside the folder, so that moving it there takes no time
    $new = "$folder.$([guid]::NewGuid().ToString('N').Substring(0, 8))"
    New-Item -ItemType Directory -Force $new | Out-Null
    try {
        Write-Host "Downloading $from/$file"
        foreach ($name in $file, "$file.sha256") {
            try { Invoke-WebRequest "$from/$name" -OutFile (Join-Path $new $name) -UseBasicParsing }
            catch { throw "The download has failed: $($_.Exception.Message)" }
        }
        # .NET itself, because the cmdlets for this are missing where PowerShell 7 has changed the paths of 5.1
        $wanted = (Get-Content (Join-Path $new "$file.sha256") -Raw).Split(' ')[0]
        $stream = [IO.File]::OpenRead((Join-Path $new $file))
        try { $hash = [Security.Cryptography.SHA256]::Create().ComputeHash($stream) } finally { $stream.Close() }
        if ([BitConverter]::ToString($hash).Replace('-', '') -ne $wanted) { throw 'The download is damaged, try again.' }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory((Join-Path $new $file), $new)

        # only a folder with nothing but a release in it is replaced
        if (Test-Path $folder) {
            if (-not (Test-Path $folder -PathType Container)) { throw "$folder is not a folder." }
            $ours = 'beetle.exe', 'README.md', 'LICENSE', 'NOTICE', 'THIRD_PARTY_LICENSES.txt', 'docs'
            $other = @(Get-ChildItem $folder -Force | Where-Object Name -notin $ours)
            if ($other) { throw "$folder has something else in it: $($other[0].Name)" }
            # Move-Item would move file by file if this does not work, and leave the folder half empty
            try { [IO.Directory]::Move($folder, (Join-Path $new 'old')) }
            catch { throw "Beetle is running, or Windows is still checking it. Close it, wait a moment and try again. ($_)" }
        }
        # it runs only where it stays: Windows may hold a program for a moment after its first start
        try {
            [IO.Directory]::Move((Join-Path $new 'beetle'), $folder)
            $program = Join-Path $folder 'beetle.exe'
            $version = & $program --version
            if ($LASTEXITCODE -ne 0) { throw 'The program does not run on this system.' }
        }
        catch {
            if (Test-Path (Join-Path $new 'old')) {
                if (Test-Path $folder) { [IO.Directory]::Move($folder, (Join-Path $new 'failed')) }
                [IO.Directory]::Move((Join-Path $new 'old'), $folder)
            }
            throw
        }
    }
    finally {
        Remove-Item $new -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Installed $version in $folder"

    if ($folder -eq $own) {
        # as it is stored, with the variables in it
        $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
        $path = $key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
        if (($path -split ';') -notcontains $folder) {
            $key.SetValue('Path', (@($path.TrimEnd(';'), $folder) -ne '' -join ';'), 'ExpandString')
            # tells the other programs that something has changed
            [Environment]::SetEnvironmentVariable('BEETLE_INSTALLER', $null, 'User')
        }
        $key.Close()
        if (($env:Path -split ';') -notcontains $folder) { $env:Path += ";$folder" }
        $program = 'beetle'
    }
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        Write-Host 'No NVIDIA driver was found. Beetle needs one, and an RTX 20 card or later.'
    }
    Write-Host "Try: $program chat lfm3-1.7b"
}
