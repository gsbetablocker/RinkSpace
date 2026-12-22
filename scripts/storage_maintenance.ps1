# Run in the checkout that should supply the daily maintenance code.
[CmdletBinding()]
param(
    [ValidateSet('Register', 'Query', 'Unregister')]
    [string]$Action = 'Query',
    [ValidatePattern('^([01]\d|2[0-3]):[0-5]\d$')]
    [string]$At = '03:30',
    [string]$Python,
    [switch]$DryRun,
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
if ($DryRun -and $Apply) { throw 'Choose either -DryRun or -Apply.' }
$name = 'RinkSpace Storage Maintenance'
$project = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
if (-not $Python) {
    $Python = Join-Path $project '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        $Python = (Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
    }
}
$exe = (Get-Item -LiteralPath $Python).FullName
# Pin src even when the interpreter is editable-installed against a different checkout.
$arguments = '-B -c "import sys; sys.path.insert(0,''src''); from rinkspace.cli import main; sys.exit(main())" storage maintain --apply'
$plan = [ordered]@{
    task = $name
    action = $Action
    dry_run = [bool]($DryRun -or ($Action -ne 'Query' -and -not $Apply))
    daily_local_time = $At
    execute = $exe
    arguments = $arguments
    working_directory = $project
    multiple_instances = 'IgnoreNew'
}
if ($plan.dry_run) {
    $plan | ConvertTo-Json
    return
}
$existing = Get-ScheduledTask -TaskPath '\' | Where-Object { $_.TaskName -eq $name }
if ($Action -eq 'Register') {
    $run = New-ScheduledTaskAction -Execute $exe -Argument $arguments -WorkingDirectory $project
    $trigger = New-ScheduledTaskTrigger -Daily -At ([datetime]::ParseExact($At, 'HH:mm', [cultureinfo]::InvariantCulture))
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([timespan]::Zero) -Priority 7
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $name -TaskPath '\' -Action $run -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
    $existing = Get-ScheduledTask -TaskName $name -TaskPath '\'
}
if ($Action -eq 'Unregister' -and $existing) {
    Unregister-ScheduledTask -TaskPath '\' -TaskName $name -Confirm:$false
    $existing = $null
}
$plan.registered = [bool]$existing
if ($existing) {
    $info = Get-ScheduledTaskInfo -TaskName $name -TaskPath '\'
    $plan.state = [string]$existing.State
    $plan.last_result = $info.LastTaskResult
    $plan.next_run = $info.NextRunTime
    $plan.installed_action = $existing.Actions | Select-Object Execute, Arguments, WorkingDirectory
}
$plan | ConvertTo-Json -Depth 4
