[CmdletBinding()]
param([string]$Variant='', [switch]$Fresh, [switch]$Wait, [string]$Config='', [string]$Registration='')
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
    if ($Registration) {
        if ($Config) { throw 'Specify either a programme registration or a viewer configuration.' }
        $record=Get-Content -LiteralPath $Registration -Raw -Encoding UTF8 | ConvertFrom-Json
        $Config=Join-Path $record.runtime 'viewer3d.json'
        $scene=Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
        $selected=@($scene.variants | Where-Object { $_.id -eq $scene.default_variant })
        if ($selected.Count -ne 1 -or $selected[0].parameter_sha256 -ne $record.sha256) {
            throw 'The 3D configuration does not match the registered programme trajectory.'
        }
    }
    $basePython=Get-RinkSpacePythonPath $projectRoot
    if (-not (Test-Path -LiteralPath $basePython)) { throw 'Project Python is missing.' }
    $dataRoot=(& $basePython -B -c 'import sys; from rinkspace.storage import configured_data_root; print(configured_data_root(sys.argv[1]))' $projectRoot | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $dataRoot) { throw 'Cannot resolve the RinkSpace Data directory.' }
    $python=Join-Path $dataRoot 'runtime_tools\results3d\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw 'Viewer environment is missing. Run environments\install_viewer3d.ps1 once.' }
    $work=Join-Path $dataRoot 'workbench\results3d'
    [void][IO.Directory]::CreateDirectory($work)
    $values=@('-B','-X','utf8','-m','rinkspace.viewer3d.app','--project',$projectRoot,'--data-root',$dataRoot)
    if ($Config) { $values+=@('--config',$Config) }
    if ($Variant) { $values+=@('--variant',$Variant) }
    if ($Fresh) { $values+='--fresh' }
    if ($Wait) {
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
    Add-Type -AssemblyName System.Windows.Forms
    [void][System.Windows.Forms.MessageBox]::Show([string]$_,'RinkSpace 3D player - startup failed')
    exit 1
}
