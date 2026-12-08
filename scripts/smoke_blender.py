"""Actual Blender smoke test, deliberately NOT a fidelity qualification."""
import json,os,sys,subprocess
from pathlib import Path
from PIL import Image
import numpy as np
from metrics import geometric
from incidents import record,classify
root=Path(__file__).resolve().parents[1];os.chdir(root)
out=Path(os.environ.get('CS_SMOKE_DIR',str(root/'experiments/runs/sedan-smoke'))).resolve();out.mkdir(parents=True,exist_ok=True)
def blender(src,script,dest,extra=None):
 env={**os.environ,'CS_PROFILE':str(root/'profiles/fixture-sedan.json'),'CS_RESOLUTION':os.environ.get('CS_SMOKE_RESOLUTION','384'),'CS_SAMPLES':os.environ.get('CS_SMOKE_SAMPLES','64' if os.environ.get('CS_LOCAL_INCIDENTS')=='1' else '8'),'CS_DENOISE':os.environ.get('CS_DENOISE','0'),**(extra or {})}
 cmd=['blender','--disable-autoexec','-b']+([str(src)] if src else [])+['--python-exit-code','1','-P','scripts/'+script,'--',str(dest)]
 print('Blender: '+script+' -> '+str(dest),flush=True)
 logpath=out/(script+'.'+Path(dest).name+'.log')
 with logpath.open('w') as log:
  result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
 print('\n'.join(logpath.read_text().splitlines()[-30:]),flush=True)
 if result.returncode and os.environ.get('CS_LOCAL_INCIDENTS')=='1':
  stage={'make_test_sedan.py':'prepare','prepare.py':'prepare','render.py':'photo','export.py':'export','import_glb.py':'import'}.get(script,'worker')
  record(stage,classify(logpath.read_text(errors='replace')))
 result.check_returncode()
source=out/'fixture.blend';prepared=out/'neutral.blend';raw=out/'TEST_ONLY_sedan.glb';ref=out/'reference';cand=out/'candidate'
blender(None,'make_test_sedan.py',source)
blender(source,'prepare.py',prepared)
blender(prepared,'render.py',ref)
blender(prepared,'export.py',raw)
subprocess.run(['node','scripts/validate.cjs',str(raw)],check=True)
blender(prepared,'import_glb.py',raw)
blender(raw.with_suffix('.blend'),'render.py',cand,{'CS_CAMERAS':str(ref/'cameras.json')})
names=sorted(p.name for p in ref.glob('*.png'));assert len(names)==24 and names==sorted(p.name for p in cand.glob('*.png'))
assert json.loads((ref/'cameras.json').read_text())==json.loads((cand/'cameras.json').read_text())
rows=[]
for n in names:
 x,y=[np.array(Image.open(d/n).convert('RGBA')) for d in (ref,cand)]
 rows.append({'image':n,**geometric(x,y)})
report={'status':'TECHNICAL_TEST_ONLY','vehicle':'original dimensional sedan fixture; NOT BMW','views':len(rows),'bytes_raw':raw.stat().st_size,'iou_min':min(r['iou'] for r in rows),'edge_ssim_min':min(r['edge_ssim'] for r in rows),'inliers_min':min(r['inliers'] for r in rows),'dino':None,'lpips':None,'compression':'not attempted in this smoke test','release':'BLOCKED','rows':rows}
(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
