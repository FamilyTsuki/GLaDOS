<#
.SYNOPSIS
    Keeps the RGB dark when the PC is woken by the network (Wake-on-LAN from the GLaDOS phone app),
    and brings it back as soon as someone touches the keyboard or mouse.

.DESCRIPTION
    Lighting goes through SignalRGB: its free URL commands apply "Solid Color" in black, then the
    effect that was running before (read from SignalRGB's registry settings).

    -Install     registers the scheduled task "GLaDOS RGB" that runs this script at every wake.
    -Uninstall   removes it.
    (no switch)  what the task runs: if the network woke the PC, lights off until user input.
    -Off / -On   by hand, to test.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\rgb_on_wake.ps1 -Install
#>
[CmdletBinding()]
param(
    [switch]$Install,
    [switch]$Uninstall,
    [switch]$Off,
    [switch]$On
)

$ErrorActionPreference = 'Stop'
$TaskName = 'GLaDOS RGB'
$Selected = 'HKCU:\Software\WhirlwindFX\SignalRgb\effects\selected'
$StateFile = Join-Path $env:LOCALAPPDATA 'GLaDOS\rgb_effect_before_wake.txt'
$Dark = 'Solid Color'

function Invoke-SignalRgb([string]$Effect, [string]$Query = '') {
    $name = [Uri]::EscapeDataString($Effect)
    $suffix = if ($Query) { "$Query&-silentlaunch-" } else { '-silentlaunch-' }
    Start-Process "signalrgb://effect/apply/$name`?$suffix"
}

function Get-CurrentEffect {
    (Get-ItemProperty $Selected -ErrorAction SilentlyContinue).name
}

function Set-LightsOff {
    $current = Get-CurrentEffect
    # Already dark from an earlier network wake: keep the effect saved back then.
    if ($current -and $current -ne $Dark) {
        New-Item -ItemType Directory -Force (Split-Path $StateFile) | Out-Null
        Set-Content $StateFile $current -Encoding utf8
    }
    Invoke-SignalRgb $Dark 'color=%23000000&breathe=false'
}

function Set-LightsOn {
    $effect = if (Test-Path $StateFile) { (Get-Content $StateFile -Raw).Trim() } else { '' }
    if (-not $effect) { return }
    Invoke-SignalRgb $effect
    Remove-Item $StateFile -ErrorAction SilentlyContinue
}

function Test-NetworkWake {
    # The wake event names its source (e.g. "Realtek PCIe GbE Family Controller") ...
    $nics = @(Get-NetAdapter -Physical -ErrorAction SilentlyContinue | ForEach-Object InterfaceDescription)
    $wake = Get-WinEvent -FilterHashtable @{
        LogName = 'System'; ProviderName = 'Microsoft-Windows-Power-Troubleshooter'; Id = 1
    } -MaxEvents 1 -ErrorAction SilentlyContinue
    $text = ''
    if ($wake -and $wake.TimeCreated -gt (Get-Date).AddMinutes(-5)) {
        $text = ([xml]$wake.ToXml()).Event.EventData.Data |
            Where-Object Name -eq 'WakeSourceText' | ForEach-Object '#text'
    }
    # ... and powercfg says the same, in case the event has no text.
    $text = "$text`n" + (powercfg /lastwake | Out-String)
    foreach ($nic in $nics) {
        if ($nic -and $text.Contains($nic)) { return $true }
    }
    return $false
}

Add-Type -Namespace GLaDOS -Name Input -MemberDefinition @'
[StructLayout(LayoutKind.Sequential)]
public struct LASTINPUTINFO { public uint cbSize; public uint dwTime; }
[DllImport("user32.dll")] static extern bool GetLastInputInfo(ref LASTINPUTINFO info);
public static uint LastInput() {
    var info = new LASTINPUTINFO(); info.cbSize = (uint)Marshal.SizeOf(info);
    GetLastInputInfo(ref info); return info.dwTime;
}
'@

if ($Install) {
    $script = $PSCommandPath
    $xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>RGB off when the GLaDOS app wakes the PC over the network; back on at the first keyboard or mouse input.</Description></RegistrationInfo>
  <Triggers>
    <EventTrigger>
      <Subscription>&lt;QueryList&gt;&lt;Query Id="0" Path="System"&gt;&lt;Select Path="System"&gt;*[System[Provider[@Name='Microsoft-Windows-Power-Troubleshooter'] and EventID=1]]&lt;/Select&gt;&lt;/Query&gt;&lt;/QueryList&gt;</Subscription>
    </EventTrigger>
  </Triggers>
  <Principals><Principal id="Author"><UserId>$env:USERDOMAIN\$env:USERNAME</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>powershell.exe</Command>
      <Arguments>-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "$script"</Arguments>
    </Exec>
  </Actions>
</Task>
"@
    Register-ScheduledTask -TaskName $TaskName -Xml $xml -Force | Out-Null
    Write-Host "Task '$TaskName' installed: RGB stays off when the network wakes the PC."
    return
}
if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Set-LightsOn
    Write-Host "Task '$TaskName' removed."
    return
}
if ($Off) { Set-LightsOff; return }
if ($On) { Set-LightsOn; return }

# Run by the task at each wake. SignalRGB needs a moment to come back from sleep.
Start-Sleep -Seconds 3
if (-not (Test-NetworkWake)) {
    Set-LightsOn  # A keyboard/mouse wake after a network wake: make sure the lights are back.
    return
}
Set-LightsOff
$since = [GLaDOS.Input]::LastInput()
# SignalRGB may restore its own effect while it finishes waking up: check once more.
Start-Sleep -Seconds 10
if ((Get-CurrentEffect) -ne $Dark) { Set-LightsOff }
# Lights stay off until someone uses the PC; the PC may sleep again meanwhile, that's fine.
while ([GLaDOS.Input]::LastInput() -eq $since) { Start-Sleep -Seconds 2 }
Set-LightsOn
