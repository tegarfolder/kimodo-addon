# Installs Kimodo on this PC: tools, project, Python packages and models.
# The user installs the Blender add-on by hand; the last lines explain how.
# Started by "Install Kimodo.bat". Safe to run again: finished steps are skipped or only checked.
param(
    [string]$InstallDir = "$env:SystemDrive\kimodo-addon",
    [string]$ModelsFrom = (Join-Path $PSScriptRoot 'server\models'),
    [string]$Repo = 'https://github.com/tegarfolder/kimodo-addon.git',
    [switch]$SkipChecks    # do not check the graphics card and free disk space
)
$ErrorActionPreference = 'Stop'
$warnings = New-Object System.Collections.ArrayList

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Warn($text) { Write-Host "   $text" -ForegroundColor Yellow; [void]$warnings.Add($text) }
function Has($name) { [bool](Get-Command $name -CommandType Application -ErrorAction SilentlyContinue) }

function Update-Path {
    # Programs installed a moment ago are only in the registry's PATH, not in this window's.
    $parts = @($env:Path, [Environment]::GetEnvironmentVariable('Path', 'Machine'),
               [Environment]::GetEnvironmentVariable('Path', 'User'), "$env:LOCALAPPDATA\Microsoft\WinGet\Links")
    $env:Path = @(($parts -join ';').Split(';') | Where-Object { $_ } | Select-Object -Unique) -join ';'
}

function Test-BuildTools {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path -LiteralPath $vswhere)) { return $false }
    [bool](& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
}

function Install-Tool($name, $id, $test, $extra) {
    if (& $test) { Write-Host "   $name is already here"; return }
    if (-not (Has 'winget')) { throw "winget is missing. Install 'App Installer' from the Microsoft Store, or install $name yourself, then run this again." }
    Write-Host "   Installing $name (Windows may ask for permission)..."
    $options = @('install', '-e', '--id', $id, '--source', 'winget', '--accept-source-agreements', '--accept-package-agreements') + $extra
    & winget $options | Out-Host
    Update-Path
    if (-not (& $test)) { throw "$name was not installed. Install it yourself (winget id $id), then run this again." }
}

function Get-Size($folder) {
    if (-not (Test-Path -LiteralPath $folder)) { return 0 }
    [long](Get-ChildItem -LiteralPath $folder -Recurse -File -Force | Measure-Object Length -Sum).Sum
}

function Main {
    Write-Host "Kimodo installer`n  from $PSScriptRoot`n  to   $InstallDir"
    Update-Path
    $python = Join-Path $InstallDir 'server\.venv\Scripts\python.exe'
    $models = Join-Path $InstallDir 'server\models'

    Step 'Checking this PC'
    if (-not (Test-Path -LiteralPath (Join-Path $ModelsFrom 'meta-llama'))) {
        throw "The models are not in $ModelsFrom. Copy the whole installer folder, including 'server'."
    }
    $ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
    if ($ram -lt 31) { Warn "This PC has $ram GB of memory. Kimodo needs about 32 GB, and more for Rephrase Prompt." }
    $modelSize = Get-Size $ModelsFrom
    if (-not $SkipChecks) {
        if (-not (Has 'nvidia-smi')) { throw 'No NVIDIA graphics card or driver found. Kimodo needs one. Install the driver from nvidia.com and run this again.' }
        $need = [math]::Max(0, $modelSize - (Get-Size $models)) / 1GB + 2
        if (-not (Test-Path -LiteralPath $python)) { $need += 10 }
        $drive = New-Object System.IO.DriveInfo ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($InstallDir)))
        $free = $drive.AvailableFreeSpace / 1GB
        if ($free -lt $need) { throw ("Drive {0} has {1:N0} GB free, but about {2:N0} GB is needed." -f $drive.Name, $free, $need) }
    }

    Step 'Step 1 of 4: tools'
    Install-Tool 'Git' 'Git.Git' { Has 'git' } @()
    Install-Tool 'uv' 'astral-sh.uv' { Has 'uv' } @()
    Install-Tool 'Visual Studio Build Tools (C++)' 'Microsoft.VisualStudio.2022.BuildTools' { Test-BuildTools } @(
        '--override', '--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended')

    Step 'Step 2 of 4: project from GitHub'
    if (Test-Path -LiteralPath (Join-Path $InstallDir '.git')) {
        & git -C $InstallDir pull --ff-only | Out-Host
        if ($LASTEXITCODE) { Warn 'The project was already there and could not be updated. The existing version is used.' }
    } else {
        if ((Test-Path -LiteralPath $InstallDir) -and (Get-ChildItem -LiteralPath $InstallDir -Force)) {
            throw "$InstallDir already exists and holds something else. Move it away, or choose another folder with -InstallDir."
        }
        & git clone $Repo $InstallDir | Out-Host
        if ($LASTEXITCODE) { throw 'The project could not be downloaded from GitHub. Check the internet connection.' }
    }

    Step 'Step 3 of 4: Python packages (about 5 GB, this takes a while)'
    $setup = Join-Path $InstallDir 'server\setup_windows.bat'
    $done = $false  # after "Setup done" it lists steps that this installer does or explains itself
    & cmd.exe /d /c "`"$setup`" < nul" | ForEach-Object {  # nul answers its "Press any key"
        if ($_ -match '^Setup done') { $done = $true }
        if (-not $done) { Write-Host $_ }
    }
    if ($LASTEXITCODE) { throw 'The Python packages could not be installed. See the message above.' }
    & $python -W ignore -c 'import sys, torch; sys.exit(not torch.cuda.is_available())' | Out-Host
    if ($LASTEXITCODE) { Warn 'PyTorch cannot use the graphics card. Update the NVIDIA driver, restart the PC and run this again.' }

    Step ("Step 4 of 4: models ({0:N0} GB)" -f ($modelSize / 1GB))
    & robocopy $ModelsFrom $models /E /R:3 /W:5 /NDL /NJH /NJS | Out-Host
    if ($LASTEXITCODE -ge 8) { throw 'The models could not be copied. Run this again to continue.' }
    & $python -W ignore (Join-Path $InstallDir 'server\model_files.py') --check | Out-Host
    if ($LASTEXITCODE) { throw 'Some models are missing, see the list above. Copy the whole installer folder again.' }

    # The user installs the add-on: this script cannot know where Blender is or which version is used.
    $zip = Get-ChildItem -Path (Join-Path $InstallDir 'dist') -Filter 'kimodo-*.zip' |
        Sort-Object { [version]($_.BaseName -replace '^kimodo-', '') } | Select-Object -Last 1
    if (-not $zip) { throw "The add-on zip is missing in $InstallDir\dist." }

    Write-Host "`nThe Kimodo server is installed in $InstallDir" -ForegroundColor Green
    foreach ($w in $warnings) { Write-Host "  Note: $w" -ForegroundColor Yellow }
    Write-Host "`nNow install the add-on in Blender 4.2 or newer:" -ForegroundColor Cyan
    Write-Host '1. Edit > Preferences > Get Extensions > arrow at the top right > Install from Disk. Choose this file:'
    Write-Host "     $($zip.FullName)" -ForegroundColor White
    Write-Host '2. In the 3D Viewport press N, open the Kimodo tab and click Set Up Start Server.'
    Write-Host '3. Set Start Server File to:'
    Write-Host "     $(Join-Path $InstallDir 'server\start_kimodo_server.bat')" -ForegroundColor White
    Write-Host '4. Click Start Server in the Kimodo tab.'
}

$log = Join-Path $env:TEMP 'kimodo-install.log'
try { Start-Transcript -Path $log | Out-Null } catch { }
$code = 0
try { Main } catch {
    $code = 1
    Write-Host "`nInstallation stopped: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Log: $log"
}
try { Stop-Transcript | Out-Null } catch { }
exit $code
