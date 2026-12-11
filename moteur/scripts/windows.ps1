param([Parameter(Mandatory=$true)][ValidateSet('install','start','test','stop','update','report','diagnostic','import','qualify','importvehicle','train','adddata','downloadrefs','registerrefs','prepare3d')][string]$Action)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Repo = Split-Path -Parent $Root
Set-Location -LiteralPath $Root
$Local = Join-Path $Repo 'local'
$Lock = Join-Path $Local 'worker.json'
$Py = Join-Path $Repo '.venv\Scripts\python.exe'
$IncidentStage='startup'
$DependencyStamp=Join-Path $Local 'dependencies.sha256'
$Expected = 'https://github.com/ColorShift-FR/colorshift-3d-pipeline.git'
function Refresh-Path {
    $env:Path = (@($env:Path,[Environment]::GetEnvironmentVariable('Path','Machine'),[Environment]::GetEnvironmentVariable('Path','User')) -join ';')
}
function Find-Exe([string]$Name,[string[]]$Candidates=@()) {
    $cmd = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if($cmd){ return $cmd.Source }
    foreach($p in $Candidates) { if($p -and (Test-Path -LiteralPath $p -PathType Leaf)){return $p} }
    return $null
}
function Invoke-Checked([string]$Exe,[string[]]$Arguments=@()) {
    & $Exe @Arguments
    if($LASTEXITCODE -ne 0){throw "$Exe : exit code $LASTEXITCODE"}
}
function Install-Winget([string]$Id) {
    $winget=Find-Exe 'winget.exe'
    if(!$winget){throw 'WinGet absent. Installer App Installer depuis Microsoft Store.'}
    Invoke-Checked $winget @('install','--id',$Id,'--exact','--source','winget','--accept-package-agreements','--accept-source-agreements','--disable-interactivity')
    Refresh-Path
}
function Find-Blender {
    $paths=@()
    foreach($dir in @("$env:ProgramFiles\Blender Foundation","$env:LOCALAPPDATA\Programs\Blender Foundation")){
        if(Test-Path -LiteralPath $dir){$paths+=@(Get-ChildItem -LiteralPath $dir -Directory -ErrorAction SilentlyContinue | Where-Object Name -Like 'Blender 4.5*' | ForEach-Object {Join-Path $_.FullName 'blender.exe'})}
    }
    Find-Exe 'blender.exe' $paths
}
function Find-Ktx {
    $paths=@()
    foreach($dir in @("$env:ProgramFiles\KTX-Software","$env:ProgramFiles\KTX Software","$env:LOCALAPPDATA\Programs\KTX-Software")){
        if(Test-Path -LiteralPath $dir){$paths+=@(Get-ChildItem -LiteralPath $dir -Filter 'ktx.exe' -File -Recurse -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)}
    }
    Find-Exe 'ktx.exe' $paths
}
function Find-BasePython {
    $launcher=Find-Exe 'py.exe' @("$env:LOCALAPPDATA\Programs\Python\Launcher\py.exe","$env:WINDIR\py.exe")
    if($launcher){
        $path=& $launcher -3.11 -c 'import sys;print(sys.executable)' 2>$null
        if($LASTEXITCODE -eq 0 -and $path -and (Test-Path -LiteralPath $path)){return $path}
    }
    foreach($path in @("$env:LOCALAPPDATA\Programs\Python\Python311\python.exe","$env:ProgramFiles\Python311\python.exe")){
        if(Test-Path -LiteralPath $path){return $path}
    }
    return $null
}

function Find-Gh {
    Find-Exe 'gh.exe' @("$env:ProgramFiles\GitHub CLI\gh.exe","$env:LOCALAPPDATA\Programs\GitHub CLI\gh.exe")
}
function Enable-Incidents {
    $gh=Find-Gh
    if(!$gh){Install-Winget 'GitHub.cli';$gh=Find-Gh}
    if(!$gh){throw 'GitHub CLI introuvable.'}
    $env:Path=(Split-Path -Parent $gh)+';'+$env:Path
    # Windows PowerShell 5.1 can turn native stderr into a terminating error
    # even with 2>$null when ErrorActionPreference is Stop.
    $previousPreference=$ErrorActionPreference
    $previousPrompt=$env:GH_PROMPT_DISABLED
    try {
        $ErrorActionPreference='Continue'
        & $gh auth status --hostname github.com *> $null
        $authExit=$LASTEXITCODE
        if($authExit -ne 0){
            Write-Host 'Connexion GitHub requise pour la remontee des incidents.'
            Remove-Item Env:GH_PROMPT_DISABLED -ErrorAction SilentlyContinue
            & $gh auth login --hostname github.com --git-protocol https --web --skip-ssh-key
            $authExit=$LASTEXITCODE
        }
        if($authExit -eq 0){
            & $gh repo view 'ColorShift-FR/colorshift-3d-pipeline' --json nameWithOwner
            $authExit=$LASTEXITCODE
        }
        if($authExit -ne 0){
            Write-Warning 'GitHub non authentifie ou depot inaccessible. Installation locale poursuivie ; incidents conserves localement.'
        }
    } finally {
        $ErrorActionPreference=$previousPreference
        $env:GH_PROMPT_DISABLED='1'
    }
}
function Dependency-Hash {
    $hashes=@('requirements.txt','scripts/dependencies-version.txt') | ForEach-Object {(Get-FileHash -LiteralPath (Join-Path $Root $_) -Algorithm SHA256).Hash}
    return ($hashes -join ':')
}
function Flush-Incidents {
    $gh=Find-Gh
    if($gh){$env:Path=(Split-Path -Parent $gh)+';'+$env:Path}
    if(Test-Path -LiteralPath $Py){& $Py (Join-Path $Root 'scripts\incidents.py') flush}
}
function Report-Failure([string]$Stage,[string]$Code){
    $gh=Find-Gh
    if($gh){$env:Path=(Split-Path -Parent $gh)+';'+$env:Path}
    if(Test-Path -LiteralPath $Py){
        & $Py (Join-Path $Root 'scripts\incidents.py') record $Stage $Code
    }else{
        $folder=Join-Path $Local 'incidents'
        New-Item -ItemType Directory -Force -Path $folder | Out-Null
        $data=@{stage=$Stage;code=$Code;revision='unknown'} | ConvertTo-Json -Compress
        [IO.File]::WriteAllText((Join-Path $folder ("setup-"+$Stage+"-"+$Code+".json")),$data)
    }
}

function Configure-Environment {
    Refresh-Path
    $blender=Find-Blender
    $node=Find-Exe 'node.exe' @("$env:ProgramFiles\nodejs\node.exe")
    $ktx=Find-Ktx
    if(!$blender -or !$node){throw 'Blender ou Node.js absent. Lancer outils/INSTALLATION.bat.'}
    $dirs=@((Split-Path -Parent $blender),(Split-Path -Parent $node))
    if($ktx){$dirs+=(Split-Path -Parent $ktx)}
    $env:Path=($dirs -join ';')+';'+$env:Path
    if(!$env:CS_DEVICE){$env:CS_DEVICE='AUTO'}
    if(!$env:CS_DENOISE){$env:CS_DENOISE='1'}
    $env:PYTHONUTF8='1'
    $env:PYTHONUNBUFFERED='1'
}
function Require-Idle {
    if(Test-Path -LiteralPath $Lock){throw 'Un traitement est actif ou son verrou persiste. Lancer outils/ARRETER.bat.'}
}
function Require-Git {
    $git=Find-Exe 'git.exe' @("$env:ProgramFiles\Git\cmd\git.exe")
    if(!$git){throw 'Git absent. Installer Git for Windows.'}
    if(!(Test-Path -LiteralPath (Join-Path $Repo '.git'))){throw 'Ce dossier doit provenir de git clone, pas du ZIP.'}
    $remote=& $git remote get-url origin
    if($LASTEXITCODE -ne 0 -or $remote -notin @($Expected,'https://github.com/ColorShift-FR/colorshift-3d-pipeline','git@github.com:ColorShift-FR/colorshift-3d-pipeline.git')){throw 'Remote inattendu. Aucun changement effectue.'}
    $branch=& $git branch --show-current
    if($LASTEXITCODE -ne 0 -or $branch -ne 'main'){throw 'Seule la branche main est prise en charge.'}
    return $git
}
function Require-Clean([string]$Git) {
    $changes=& $Git status --porcelain
    if($LASTEXITCODE -ne 0 -or $changes){throw 'Modifications locales Git detectees. Sauvegarder manuellement avant synchronisation.'}
}
$OperationGuard=$null
try {
    # Serialize local and mobile launch/update; stop is deliberately exempt.
    if($Action -ne 'stop' -and !($Action -eq 'install' -and $env:CS_NESTED_INSTALL -eq '1')){
        New-Item -ItemType Directory -Force -Path $Local | Out-Null
        try{$OperationGuard=[IO.File]::Open((Join-Path $Local 'operation.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)}catch{throw 'Une autre operation ColorShift est active. Aucun changement.'}
    }
    . (Join-Path $Root 'scripts\layout.ps1')
    Initialize-CSLayout $Root
    New-Item -ItemType Directory -Force -Path $Local | Out-Null
    switch($Action){
        'install' {
            Require-Idle
            $IncidentStage='install'
            Refresh-Path
            Enable-Incidents
            if(!(Find-BasePython)){Install-Winget 'Python.Python.3.11'}
            if(!(Find-Blender)){Install-Winget 'BlenderFoundation.Blender.LTS.4.5'}
            if(!(Find-Exe 'node.exe' @("$env:ProgramFiles\nodejs\node.exe"))){Install-Winget 'OpenJS.NodeJS.LTS'}
            if(!(Find-Ktx)){
                $installer=Join-Path $Local 'KTX-Software-4.4.2-Windows-x64.exe'
                $url='https://github.com/KhronosGroup/KTX-Software/releases/download/v4.4.2/KTX-Software-4.4.2-Windows-x64.exe'
                $hash='1f323b0fec19794f5e6c0425a61d4b1da396872a10be862d105f4f4b2d2957fe'
                Write-Host 'Installation KTX-Software officielle (valider la fenetre si necessaire).'
                Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $installer
                if((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne $hash){throw 'SHA256 KTX incorrect; installateur non execute.'}
                $process=Start-Process -FilePath $installer -Wait -PassThru
                if($process.ExitCode -ne 0){throw 'Installation KTX interrompue.'}
                Refresh-Path
            }
            Configure-Environment
            $base=Find-BasePython
            if(!$base){throw 'Python 3.11 introuvable. Relancer apres installation.'}
            if(!(Test-Path -LiteralPath $Py)){Invoke-Checked $base @('-m','venv',(Join-Path $Repo '.venv'))}
            Initialize-CSLayout $Root
            Invoke-Checked $Py @('-m','pip','install','--upgrade','pip')
            Invoke-Checked $Py @('-m','pip','install','torch==2.8.0','torchvision==0.23.0','--index-url','https://download.pytorch.org/whl/cu128')
            Invoke-Checked $Py @('-m','pip','install','-r','requirements.txt')
            $npm=Find-Exe 'npm.cmd' @("$env:ProgramFiles\nodejs\npm.cmd")
            if(!$npm){throw 'npm introuvable.'}
            Invoke-Checked $npm @('--prefix',$Root,'install','--no-save','--package-lock=false','@gltf-transform/cli@4','gltf-validator')
            Invoke-Checked $Py @('scripts/optimize.py','--check')
            if(!(Find-Ktx)){throw 'KTX introuvable. Ajouter le dossier bin de KTX au PATH, puis relancer.'}
            Invoke-Checked (Find-Ktx) @('--version')
            Invoke-Checked $Py @('-c','import torch; print(torch.__version__); assert torch.cuda.is_available(), "CUDA indisponible: pilote NVIDIA a mettre a jour"; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory // 1048576, "MiB VRAM")')
            Invoke-Checked (Find-Blender) @('--disable-autoexec','-b','--python-exit-code','1','-P','scripts/gpu_probe.py')
            Invoke-Checked $Py @('-m','unittest','discover','-s','tests','-v')
            [IO.File]::WriteAllText($DependencyStamp,(Dependency-Hash))
            Flush-Incidents
            Write-Host 'Installation terminee. Lancer DEMARRER.bat.'
        }
        {$_ -in @('start','test','train','adddata','downloadrefs','registerrefs','prepare3d')} {
            Require-Idle
            # A standalone CFV test may already have installed the only new
            # requirement. Reconcile only the known prior installation stamp.
            if((Test-Path -LiteralPath $Py) -and (Test-Path -LiteralPath $DependencyStamp) -and (Get-Content -LiteralPath $DependencyStamp -Raw) -ne (Dependency-Hash)){
                & $Py (Join-Path $Root 'scripts\cs_dependency_stamp.py') $Root $DependencyStamp
            }
            if(!(Test-Path -LiteralPath $Py) -or !(Test-Path -LiteralPath $DependencyStamp) -or (Get-Content -LiteralPath $DependencyStamp -Raw) -ne (Dependency-Hash)){
                if($env:CS_MOBILE_NONINTERACTIVE -eq '1'){throw 'Dependances a installer sur le PC avant le demarrage distant.'}
                Write-Host 'Installation initiale ou dependances modifiees.'
                $env:CS_NESTED_INSTALL='1'
                try{Invoke-Checked 'powershell.exe' @('-NoProfile','-ExecutionPolicy','Bypass','-File',(Join-Path $Root 'scripts\windows.ps1'),'-Action','install')}finally{Remove-Item Env:CS_NESTED_INSTALL -ErrorAction SilentlyContinue}
            }
            Configure-Environment
            Flush-Incidents
            $mode='catalog'
            if($Action -eq 'test'){$mode='test'}
            if($Action -eq 'train'){$mode='train'}
            if($Action -eq 'adddata'){$mode='adddata'}
            if($Action -eq 'prepare3d'){$mode='prepare3d'}
            if($Action -eq 'downloadrefs'){$mode='downloadrefs'}
            if($Action -eq 'registerrefs'){$mode='registerrefs'}
            if($mode -eq 'test'){Write-Host 'Test technique : berline generique, PAS une BMW authentique.'}
            & $Py -u (Join-Path $Root 'scripts\local_runner.py') $mode
            $workerExit=$LASTEXITCODE
            if($workerExit -eq 2){if($mode -eq 'registerrefs'){Write-Host 'Activation non effectuee : consulter le diagnostic ci-dessus.'}else{Write-Host 'Publication bloquee : consulter les logs locaux.'}}
            exit $workerExit
        }
        'stop' {
            if(!(Test-Path -LiteralPath $Lock)){Write-Host 'Aucun traitement ColorShift actif.';break}
            $data=Get-Content -LiteralPath $Lock -Raw | ConvertFrom-Json
            $workerId=[int]$data.pid
            $script=Join-Path $Root 'scripts\local_runner.py'
            $proc=Get-CimInstance Win32_Process -Filter "ProcessId=$workerId"
            if($proc -and $proc.CommandLine -and $proc.CommandLine.IndexOf($script,[StringComparison]::OrdinalIgnoreCase) -ge 0 -and $proc.Name -ieq 'python.exe'){
                Invoke-Checked "$env:WINDIR\System32\taskkill.exe" @('/PID',"$workerId",'/T','/F')
                if($data.mode -eq 'train' -and (Test-Path -LiteralPath $Py)){
                    $gh=Find-Gh
                    if($gh){$env:Path=(Split-Path -Parent $gh)+';'+$env:Path}
                    & $Py (Join-Path $Root 'scripts\cs_training_dashboard.py') stop
                }
                Write-Host 'Traitement ColorShift arrete.'
            } elseif($proc) {
                Write-Host 'PID reutilise ou non identifiable : aucun autre processus arrete.'
            } else {Write-Host 'Verrou obsolete.'}
            Remove-Item -LiteralPath $Lock -Force -ErrorAction SilentlyContinue
        }
        'update' {
            Require-Idle
            $git=Require-Git;Require-Clean $git
            Invoke-Checked $git @('pull','--ff-only','origin','main')
            Write-Host 'Code mis a jour. Relancer outils/INSTALLATION.bat si les dependances changent.'
        }
        'report' {
            Require-Idle
            Write-Host 'Synchronisation des incidents uniquement. Le suivi de l apprentissage est automatique pendant ENTRAINER.'
            Flush-Incidents
        }
        'import' {
            Require-Idle
            Configure-Environment
            & $Py -u (Join-Path $Root 'scripts\intake_bmw.py')
            exit $LASTEXITCODE
        }
        'importvehicle' {
            Require-Idle
            Configure-Environment
            & $Py -u (Join-Path $Root 'scripts\intake_vehicle.py')
            exit $LASTEXITCODE
        }
        'qualify' {
            Require-Idle
            Configure-Environment
            Flush-Incidents
            & $Py -u (Join-Path $Root 'scripts\qualification_test.py')
            exit $LASTEXITCODE
        }
        'diagnostic' {
            $IncidentStage='diagnostic'
            Configure-Environment
            Invoke-Checked (Find-Blender) @('--disable-autoexec','-b','--python-exit-code','1','-P','scripts/gpu_probe.py')
            Invoke-Checked $Py @('-c','import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")')
            Invoke-Checked $Py @('scripts/optimize.py','--check')
        }
    }
    exit 0
} catch {
    Write-Host ("ERREUR: "+$_.Exception.Message) -ForegroundColor Red
    if($Action -ne 'stop'){try{Report-Failure $IncidentStage 'DEPENDENCY_FAILED'}catch{Write-Host 'Incident non transmis; consulter les logs locaux.'}}
    exit 1
} finally {
    if($OperationGuard){$OperationGuard.Dispose()}
}
