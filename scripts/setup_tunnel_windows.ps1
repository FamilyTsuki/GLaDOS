<#
.SYNOPSIS
    Makes GLaDOS on this Windows PC reachable from the phone anywhere, through a Cloudflare tunnel.

.DESCRIPTION
    Prepare first in the Cloudflare dashboard (one.dash.cloudflare.com), as listed in training\TODO_PC_FIXE.md:
      Networks > Tunnels > Create a tunnel (cloudflared) named "glados", copy its token, and add the
      public hostname glados.<your domain> -> https://localhost:8050 (TLS: "No TLS Verify" on, the
      console's certificate is signed by GLaDOS's own CA).

    This script then:
    1. Installs cloudflared (winget) and registers the tunnel as a Windows service (one admin prompt).
    2. Writes webapp.public_url into configs\machines\win32.yaml.
    3. With -Autostart: starts GLaDOS at logon (scheduled task "GLaDOS").
    4. With -NoSleep: never sleeps while plugged in, so GLaDOS stays reachable.

    Safe to run again.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_tunnel_windows.ps1 -Token eyJh... -PublicUrl https://glados.example.com -Autostart -NoSleep
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Token,
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^https://[A-Za-z0-9.-]+/?$')]
    [string]$PublicUrl,
    [switch]$Autostart,
    [switch]$NoSleep
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$PublicUrl = $PublicUrl.TrimEnd('/')

function Write-Step([string]$Message) { Write-Host "`n==> $Message" -ForegroundColor Cyan }

Write-Step 'cloudflared'
if (-not (Get-Command cloudflared -ErrorAction SilentlyContinue)) {
    winget install --id Cloudflare.cloudflared -e --accept-source-agreements --accept-package-agreements
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}
$cloudflared = (Get-Command cloudflared).Source
if (Get-Service -Name cloudflared -ErrorAction SilentlyContinue) {
    Write-Host 'The cloudflared service already exists; to change the token: cloudflared service uninstall, then re-run.'
} else {
    # The token is passed on the admin command line once; cloudflared stores it in the service.
    Start-Process $cloudflared -Verb RunAs -Wait -ArgumentList 'service', 'install', $Token
}

Write-Step "webapp.public_url = $PublicUrl"
$overlay = Join-Path $Root 'configs\machines\win32.yaml'
$text = Get-Content $overlay -Raw
$line = "    public_url: `"$PublicUrl`""
if ($text -match '(?m)^    public_url:.*$') {
    $text = [regex]::Replace($text, '(?m)^    public_url:.*$', $line)
} else {
    $text = $text.TrimEnd() + "`n  webapp:`n$line`n"
}
Set-Content $overlay $text -NoNewline -Encoding utf8

if ($Autostart) {
    Write-Step 'Start GLaDOS at logon (scheduled task "GLaDOS")'
    $uv = (Get-Command uv).Source
    $arguments = 'run --no-sync glados webapp --config configs\glados_extended_config.yaml --config configs\my_glados.yaml'
    $action = New-ScheduledTaskAction -Execute $uv -Argument $arguments -WorkingDirectory $Root
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    Register-ScheduledTask -TaskName 'GLaDOS' -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
}

if ($NoSleep) {
    Write-Step 'No sleep while plugged in (screen may still turn off)'
    powercfg /change standby-timeout-ac 0
    powercfg /change hibernate-timeout-ac 0
}

Write-Step 'Done. Next:'
Write-Host @"
  - Restart GLaDOS, then: uv run --no-sync glados pair
    The first link ($PublicUrl/?token=...) goes into the phone app.
  - Cloudflare Access (recommended): see the TODO, service token for the app.
"@
