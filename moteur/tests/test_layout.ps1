$ErrorActionPreference='Stop'
. (Join-Path $PWD 'scripts\layout.ps1')
$repo=Join-Path ([IO.Path]::GetTempPath()) ('cs-layout-'+[guid]::NewGuid().ToString('N'))
$engine=Join-Path $repo 'moteur'
New-Item -ItemType Directory -Force -Path $engine,(Join-Path $repo 'local'),(Join-Path $repo 'source'),(Join-Path $repo '.venv'),(Join-Path $repo 'node_modules'),(Join-Path $repo 'experiments\runs'),(Join-Path $engine 'experiments') | Out-Null
Set-Content -LiteralPath (Join-Path $repo 'local\checkpoint.txt') -Value 'preserve'
Set-Content -LiteralPath (Join-Path $repo 'source\image.txt') -Value 'preserve'
Set-Content -LiteralPath (Join-Path $repo 'node_modules\test.txt') -Value 'dependency'
Initialize-CSLayout $engine
Initialize-CSLayout $engine
if((Get-Content -LiteralPath (Join-Path $engine 'local\checkpoint.txt')) -ne 'preserve'){throw 'Checkpoint not preserved'}
if((Get-Content -LiteralPath (Join-Path $engine 'source\image.txt')) -ne 'preserve'){throw 'Source not preserved'}
if(!(Test-Path -LiteralPath (Join-Path $engine 'node_modules\test.txt'))){throw 'Node dependency not moved'}
if(!(Test-Path -LiteralPath (Join-Path $repo '.venv'))){throw 'Venv moved unexpectedly'}
if((Get-Item -LiteralPath (Join-Path $engine '.venv') -Force).LinkType -ne 'Junction'){throw 'Venv junction missing'}
# Verify that a conflict never overwrites a real directory.
$conflict=Join-Path $engine 'conflict'
New-Item -ItemType Directory -Path $conflict | Out-Null
Set-Content -LiteralPath (Join-Path $conflict 'keep.txt') -Value 'keep'
$failed=$false
try{Ensure-CSJunction $conflict (Join-Path $repo 'local')}catch{$failed=$true}
if(!$failed -or !(Test-Path -LiteralPath (Join-Path $conflict 'keep.txt'))){throw 'Conflict protection failed'}
Write-Host 'Migration idempotente et preservation des donnees validees.'
# CI runner is ephemeral. Remove only the test junctions, never follow them recursively.
foreach($link in @('local','source','.venv','experiments\runs')){
    & cmd.exe /d /c rmdir (Join-Path $engine $link)
    if($LASTEXITCODE -ne 0){throw 'Test junction cleanup failed'}
}
Remove-Item -LiteralPath $repo -Recurse -Force
