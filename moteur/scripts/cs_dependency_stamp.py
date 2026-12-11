"""Narrow migration for the CFV datasets requirement, not a general stamp bypass."""
import hashlib
import os
import sys
from pathlib import Path

BASELINE = b"numpy\nopencv-python-headless\nscikit-image\nPillow\ntransformers>=4.52,<5\ntorch\ntorchvision\nlpips\n"
CURRENT = BASELINE.replace(b"torch\n", b"datasets>=3.6,<5\ntorch\n", 1)
RUNTIME = b"windows-runtime-2\n"

def digest(data):
    return hashlib.sha256(data).hexdigest().upper()

def stamp_for(requirements, runtime):
    return digest(requirements)+":"+digest(runtime)

def eligible(previous, requirements, runtime):
    if requirements.replace(b"\r\n",b"\n") != CURRENT or runtime.replace(b"\r\n",b"\n") != RUNTIME:
        return False
    # Git on Windows can use either LF or CRLF; match actual historical bytes.
    return previous.strip().upper() in {
        stamp_for(req, run)
        for req in (BASELINE, BASELINE.replace(b"\n",b"\r\n"))
        for run in (RUNTIME, RUNTIME.replace(b"\n",b"\r\n"))
    }

def verify(requirements):
    from importlib.metadata import version
    from packaging.requirements import Requirement
    from datasets import load_dataset
    for line in requirements.decode("utf-8").splitlines():
        req=Requirement(line)
        if req.specifier and not req.specifier.contains(version(req.name), prereleases=True):
            raise ValueError("Version incompatible : "+req.name)
        version(req.name)
    import torch, torchvision
    if not torch.cuda.is_available():
        raise ValueError("CUDA indisponible")
    if version("torch").split("+")[0]!="2.8.0" or version("torchvision").split("+")[0]!="0.23.0":
        raise ValueError("Versions CUDA non conformes a l'installation ColorShift")
    # The migration changes only the Python dataset reader. Existing external
    # tooling remains covered by the matching previous installation stamp.

def reconcile(root,stamp,check=verify):
    root,stamp=Path(root),Path(stamp)
    requirements=(root/"requirements.txt").read_bytes()
    runtime=(root/"scripts"/"dependencies-version.txt").read_bytes()
    previous=stamp.read_text(encoding="utf-8-sig")
    if not eligible(previous,requirements,runtime):return False
    check(requirements)
    tmp=stamp.with_name(stamp.name+".cfv.tmp")
    try:
        tmp.write_text(stamp_for(requirements,runtime),encoding="utf-8")
        os.replace(tmp,stamp)
    finally:tmp.unlink(missing_ok=True)
    return True

if __name__=="__main__":
    try:
        ok=reconcile(sys.argv[1],sys.argv[2])
        if ok:print("Dependances CFV deja installees et verifiees : empreinte actualisee.",flush=True)
        sys.exit(0 if ok else 1)
    except Exception as exc:
        print("Verification CFV : "+str(exc),flush=True)
        sys.exit(1)
