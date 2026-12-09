# Preserve existing absolute data paths and the non-relocatable Windows venv.
# The engine only receives directory junctions; no source or checkpoint is deleted.
function Ensure-CSJunction([string]$Link,[string]$Target) {
    $Target=[IO.Path]::GetFullPath($Target).TrimEnd('\')
    if(!(Test-Path -LiteralPath $Target -PathType Container)){throw "Dossier de donnees absent : $Target"}
    $existing=Get-Item -LiteralPath $Link -Force -ErrorAction SilentlyContinue
    if($existing){
        if($existing.LinkType -ne 'Junction'){throw "Conflit de rangement : $Link existe deja. Aucun fichier ecrase."}
        $actual=[string](@($existing.Target)[0])
        if($actual.StartsWith('\??\')){$actual=$actual.Substring(4)}
        if($actual.TrimEnd('\') -ine $Target){throw "Jonction inattendue : $Link. Aucun changement."}
        return
    }
    New-Item -ItemType Junction -Path $Link -Target $Target -ErrorAction Stop | Out-Null
}
function Initialize-CSLayout([string]$Engine) {
    $Repo=Split-Path -Parent $Engine
    foreach($name in @('local','source')){
        $physical=Join-Path $Repo $name
        if(!(Test-Path -LiteralPath $physical)){New-Item -ItemType Directory -Path $physical -ErrorAction Stop | Out-Null}
        Ensure-CSJunction (Join-Path $Engine $name) $physical
    }
    $venv=Join-Path $Repo '.venv'
    if(Test-Path -LiteralPath $venv -PathType Container){Ensure-CSJunction (Join-Path $Engine '.venv') $venv}
    $oldRuns=Join-Path $Repo 'experiments\runs'
    if(Test-Path -LiteralPath $oldRuns -PathType Container){Ensure-CSJunction (Join-Path $Engine 'experiments\runs') $oldRuns}
    # Existing dependencies may be relocated as a unit (no reinstallation).
    # If two copies exist, leave both alone. No data folders are relocated.
    $oldNode=Join-Path $Repo 'node_modules'
    $newNode=Join-Path $Engine 'node_modules'
    if(!(Test-Path -LiteralPath (Join-Path $Repo 'local\worker.json')) -and (Test-Path -LiteralPath $oldNode -PathType Container) -and !(Test-Path -LiteralPath $newNode)){
        $item=Get-Item -LiteralPath $oldNode -Force
        if(!($item.Attributes -band [IO.FileAttributes]::ReparsePoint)){
            [IO.Directory]::Move($oldNode,$newNode)
            Write-Host 'Dependances Node rangees dans moteur.'
        }
    }
    # Old Python bytecode directories left by Git renames are not source files.
    # Archive only directories containing nothing except __pycache__.
    if(!(Test-Path -LiteralPath (Join-Path $Repo 'local\worker.json'))){
        foreach($name in @('scripts','photo','model3d','shared','tests','neural_tests')){
            $old=Join-Path $Repo $name
            if(!(Test-Path -LiteralPath $old -PathType Container)){continue}
            $item=Get-Item -LiteralPath $old -Force
            if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){continue}
            $children=@(Get-ChildItem -LiteralPath $old -Force)
            if($children.Count -eq 1 -and $children[0].Name -eq '__pycache__' -and $children[0].PSIsContainer -and !($children[0].Attributes -band [IO.FileAttributes]::ReparsePoint)){
                $archive=Join-Path $Repo 'local\archives-reorganisation'
                New-Item -ItemType Directory -Force -Path $archive | Out-Null
                $dest=Join-Path $archive $name
                if(!(Test-Path -LiteralPath $dest)){[IO.Directory]::Move($old,$dest)}
            }
        }
    }
}
