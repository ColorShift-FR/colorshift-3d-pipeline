param([ValidateSet('start','test','update','import','qualify','importvehicle','train','adddata','downloadrefs','registerrefs','prepare3d')][string]$Action='start')
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Repo=Split-Path -Parent $Root
Set-Location -LiteralPath $Repo
$Local=Join-Path $Repo 'local'
$Py=Join-Path $Repo '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force -Path $Local | Out-Null
$OperationGuard=$null
try{
try{$OperationGuard=[IO.File]::Open((Join-Path $Local 'operation.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)}catch{Write-Host 'Une autre operation ColorShift est active. Aucun changement.';exit 3}
if(Test-Path (Join-Path $Local 'worker.json')){Write-Host 'Arreter ColorShift avant une mise a jour : moteur/outils/ARRETER.bat.';exit 3}
. (Join-Path $Root 'scripts\layout.ps1')
try{Initialize-CSLayout $Root}catch{Write-Host ('Rangement interrompu : '+$_.Exception.Message);exit 2}
$env:Path=(@($env:Path,[Environment]::GetEnvironmentVariable('Path','Machine'),[Environment]::GetEnvironmentVariable('Path','User')) -join ';')
$env:GIT_TERMINAL_PROMPT='0'
$env:GCM_INTERACTIVE='Never'
$ghdir=Join-Path $env:ProgramFiles 'GitHub CLI'
if(Test-Path (Join-Path $ghdir 'gh.exe')){$env:Path=$ghdir+';'+$env:Path}
$env:GH_PROMPT_DISABLED='1'
$git=Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if(!$git -and (Test-Path "$env:ProgramFiles\Git\cmd\git.exe")){$git=Get-Command "$env:ProgramFiles\Git\cmd\git.exe"}
function Report([string]$Code){
    if(Test-Path -LiteralPath $Py){
        & $Py (Join-Path $Root 'scripts\incidents.py') record update $Code
    } else {
        $folder=Join-Path $Local 'incidents'
        New-Item -ItemType Directory -Force -Path $folder | Out-Null
        $data=@{stage='update';code=$Code;revision='unknown'} | ConvertTo-Json -Compress
        [IO.File]::WriteAllText((Join-Path $folder ("bootstrap-"+$Code+".json")),$data)
    }
}
if(!$git){Report 'GIT_UNAVAILABLE';Write-Host 'Git absent.';exit 1}
$origin=& $git.Source remote get-url origin
if($LASTEXITCODE -ne 0 -or $origin -notin @('https://github.com/ColorShift-FR/colorshift-3d-pipeline.git','https://github.com/ColorShift-FR/colorshift-3d-pipeline','git@github.com:ColorShift-FR/colorshift-3d-pipeline.git')){Report 'UPDATE_FAILED';Write-Host 'Remote inattendu. Arret.';exit 1}
$branch=& $git.Source branch --show-current
if($LASTEXITCODE -ne 0 -or $branch -ne 'main'){Report 'UPDATE_FAILED';Write-Host 'Branche main requise.';exit 1}
$changes=& $git.Source status --porcelain
if($LASTEXITCODE -ne 0 -or $changes){Report 'LOCAL_CHANGES';Write-Host 'Modifications locales : aucune ecriture.';exit 1}
$head=& $git.Source rev-parse HEAD
& $git.Source -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=20 fetch --no-tags origin refs/heads/main:refs/remotes/origin/main
if($LASTEXITCODE -ne 0){
    Report 'UPDATE_FAILED'
    if($Action -eq 'update'){exit 1}
    Write-Host 'GitHub inaccessible. Demarrage de la version locale existante.'
} else {
    $target=& $git.Source rev-parse origin/main
    if($head -eq $target){Write-Host "Version deja a jour : $head"} else {
        & $git.Source merge-base --is-ancestor HEAD origin/main
        if($LASTEXITCODE -ne 0){Report 'UPDATE_DIVERGED';Write-Host 'Historique divergent. Aucun changement.';exit 1}
        & $git.Source merge --ff-only origin/main
        if($LASTEXITCODE -ne 0){Report 'UPDATE_FAILED';exit 1}
        Write-Host "Version mise a jour : $target"
    }
}
# The updated layout code must be loaded after Git fast-forward.
. (Join-Path $Root 'scripts\layout.ps1')
try{Initialize-CSLayout $Root}catch{Write-Host ('Rangement interrompu : '+$_.Exception.Message);exit 2}
if($Action -eq 'update'){exit 0}
}finally{if($OperationGuard){$OperationGuard.Dispose()}}
# New process loads the UPDATED implementation, never the old in-memory script.
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\windows.ps1') -Action $Action
exit $LASTEXITCODE
