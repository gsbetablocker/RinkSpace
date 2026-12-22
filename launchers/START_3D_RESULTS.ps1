[CmdletBinding()]
param([string]$Variant='', [switch]$Fresh, [switch]$Wait, [string]$Config='', [string]$Registration='', [switch]$Check,
      [string]$Index='', [string]$Programme='', [switch]$Motion, [switch]$Benchmark)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'LOCAL_PYTHON.ps1')
$env:PYTHONPATH=(Join-Path $projectRoot 'src')+';'+$projectRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONIOENCODING='utf-8'
$env:OPENBLAS_NUM_THREADS='2'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:CUDA_VISIBLE_DEVICES=''
function Quote-PlayerArgument([string]$Value) {
    $escaped=[regex]::Replace($Value,'(\\*)"','$1$1\"')
    $escaped=[regex]::Replace($escaped,'(\\+)$','$1$1')
    return '"'+$escaped+'"'
}
try {
    $basePython=Get-RinkSpacePythonPath $projectRoot
    if (-not (Test-Path -LiteralPath $basePython)) { throw 'Project Python is missing.' }
    $dataRoot=(& $basePython -B -c 'import sys; from rinkspace.storage import configured_data_root; print(configured_data_root(sys.argv[1]))' $projectRoot | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $dataRoot) { throw 'Cannot resolve the RinkSpace Data directory.' }
    $boundParameter=''
    $boundProgramme=''
    if ($Index -or $Programme) {
        if (-not $Index -or -not $Programme -or $Registration -or $Config) {
            throw 'Supply an index and programme together to select a registered replay.'
        }
        $indexPath=(Get-Item -LiteralPath $Index).FullName
        $bindings=Get-Content -LiteralPath $indexPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $entry=$bindings.programmes.PSObject.Properties[$Programme]
        if (-not $entry) { throw ('Programme missing from replay index: ' + $Programme) }
        if ($bindings.schema -eq 'rinkspace.body-fit-continuation.v1') {
            $eventId=Split-Path -Leaf (Split-Path -Parent $indexPath)
            $eventData=Join-Path (Join-Path $dataRoot 'events') $eventId
            $parameter=Join-Path $eventData $entry.Value.parameter
            $boundParameter=$entry.Value.sha256
            $boundProgramme=$Programme
            $parameterHash = & $basePython -B -c 'import sys; from pathlib import Path; from rinkspace.io import sha256; print(sha256(Path(sys.argv[1])))' $parameter
            if ($LASTEXITCODE -ne 0 -or $parameterHash -ne $boundParameter) {
                throw 'The working motion has changed since this replay was exported.'
            }
            if ($Motion) {
                if (-not $entry.Value.motion_replay_config) { throw 'No motion-clock replay registered for this programme.' }
                $Config=Join-Path $eventData $entry.Value.motion_replay_config
            } elseif ($entry.Value.current -and $boundParameter -eq $entry.Value.registered_sha256) {
                $Registration=Join-Path (Split-Path -Parent $indexPath) $entry.Value.current
            } else {
                $Config=Join-Path $eventData $entry.Value.replay_config
            }
        } else {
            $Registration=Join-Path (Split-Path -Parent $indexPath) $entry.Value.current
        }
    }
    if ($Registration) {
        if ($Config) { throw 'Specify either a programme registration or a viewer configuration.' }
        $record=Get-Content -LiteralPath $Registration -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($Index -and ($record.programme_id -ne $Programme -or $record.sha256 -ne $entry.Value.sha256)) {
            throw 'Replay index and programme registration disagree.'
        }
        if ($record.withdrawn -eq $true) {
            throw ('This replay was withdrawn. ' + $record.status)
        }
        $Config=Join-Path $record.runtime 'viewer3d.json'
        $boundParameter=$record.sha256
        $boundProgramme=$record.programme_id
    }
    if ($boundParameter) {
        $scene=Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
        $wanted=if ($Variant -and -not $Registration) { $Variant } else { $scene.default_variant }
        $selected=@($scene.variants | Where-Object { $_.id -eq $wanted })
        if ($selected.Count -ne 1 -or $selected[0].parameter_sha256 -ne $boundParameter -or
            (-not $Registration -and $scene.programme -ne $boundProgramme)) {
            throw 'The 3D configuration does not match the registered programme trajectory.'
        }
    }
    $python=Join-Path $dataRoot 'runtime_tools\results3d\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw 'Viewer environment is missing. Run environments\install_viewer3d.ps1 once.' }
    $work=Join-Path $dataRoot 'workbench\results3d'
    [void][IO.Directory]::CreateDirectory($work)
    $values=@('-B','-X','utf8','-m','rinkspace.viewer3d.app','--project',$projectRoot,'--data-root',$dataRoot)
    if ($Config) { $values+=@('--config',$Config) }
    if ($Variant) { $values+=@('--variant',$Variant) }
    if ($Fresh) { $values+='--fresh' }
    if ($Registration -and $record.review.three_d_cache) {
        $meshPath=[string]$record.review.three_d_cache
        if (-not [IO.Path]::IsPathRooted($meshPath)) { $meshPath=Join-Path $record.runtime $meshPath }
        $values+=@('--registered-mesh',$meshPath)
    }
    if ($boundParameter -and $boundProgramme -ne 'okada_mei_sp' -and $scene.programme -ne 'okada_mei_sp') {
        $values+=@('--registered-parameter-sha256',$boundParameter)
    }
    if ($Check) { $values+='--check' }
    if ($Benchmark) { $values+='--benchmark' }
    if ($Wait -or $Check -or $Benchmark) {
        Push-Location $work
        try {
            & $python @values
            if ($LASTEXITCODE -ne 0) { throw 'The 3D player exited with an error.' }
        } finally { Pop-Location }
    } else {
        $stamp=Get-Date -Format 'yyyyMMdd_HHmmss_fff'
        $stdout=Join-Path $work ('start_'+$stamp+'.stdout.log')
        $stderr=Join-Path $work ('start_'+$stamp+'.stderr.log')
        $arguments=($values | ForEach-Object { Quote-PlayerArgument $_ }) -join ' '
        $child=Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $work -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
        Write-Output 'Loading 3D data. The player window will open when the comparison is ready.'
        Write-Output ('Startup log: '+$stdout)
        $shown=0
        while (-not $child.HasExited) {
            $lines=@(Get-Content -LiteralPath $stdout -Encoding UTF8)
            while ($shown -lt $lines.Count) {
                $line=$lines[$shown]
                $shown++
                if ($line -eq 'RinkSpace 3D ready.') { return }
                Write-Output $line
            }
            [void]$child.WaitForExit(400)
        }
        if ($child.ExitCode -ne 0) {
            throw ((Get-Content -LiteralPath $stderr -Raw -Encoding UTF8)+'; Log: '+$stderr)
        }
    }
} catch {
    if ($Check -or $Benchmark) { Write-Error -ErrorAction Continue $_; exit 1 }
    Add-Type -AssemblyName System.Windows.Forms
    [void][System.Windows.Forms.MessageBox]::Show([string]$_,'RinkSpace 3D player - startup failed')
    exit 1
}
