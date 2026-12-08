"""Privacy-preserving incident queue. Never sends raw logs, assets, metrics or credentials."""
import argparse,hashlib,json,os,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO='ColorShift-FR/colorshift-3d-pipeline'
STAGES={'update','install','startup','gpu','license','prepare','photo','export','optimize','validate','import','metrics','worker','stop','diagnostic'}
CODES={'GIT_UNAVAILABLE','UPDATE_FAILED','UPDATE_DIVERGED','LOCAL_CHANGES','DEPENDENCY_FAILED','GPU_UNAVAILABLE','CUDA_OOM','DENOISER_UNAVAILABLE','NUMPY_MISSING','MODULE_MISSING','LICENSE_BLOCKED','DIMENSION_FAILED','QUALITY_GATE_FAILED','GLTF_INVALID','KTX_FAILED','TIMEOUT','COMMAND_FAILED','WORKER_FAILED','NO_CANDIDATE','REFERENCE_BLOCKED','UNKNOWN'}
VALIDATOR_CODES=set(["ACCESSOR_ANIMATION_INPUT_NEGATIVE","ACCESSOR_ANIMATION_INPUT_NON_INCREASING","ACCESSOR_ANIMATION_SAMPLER_OUTPUT_NON_NORMALIZED_QUATERNION","ACCESSOR_ELEMENT_OUT_OF_MAX_BOUND","ACCESSOR_ELEMENT_OUT_OF_MIN_BOUND","ACCESSOR_INDEX_OOB","ACCESSOR_INDEX_PRIMITIVE_RESTART","ACCESSOR_INVALID_FLOAT","ACCESSOR_INVALID_IBM","ACCESSOR_INVALID_SIGN","ACCESSOR_JOINTS_INDEX_DUPLICATE","ACCESSOR_JOINTS_INDEX_OOB","ACCESSOR_MATRIX_ALIGNMENT","ACCESSOR_MAX_MISMATCH","ACCESSOR_MIN_MISMATCH","ACCESSOR_NON_CLAMPED","ACCESSOR_NORMALIZED_INVALID","ACCESSOR_OFFSET_ALIGNMENT","ACCESSOR_SMALL_BYTESTRIDE","ACCESSOR_SPARSE_COUNT_OUT_OF_RANGE","ACCESSOR_SPARSE_INDEX_OOB","ACCESSOR_SPARSE_INDICES_NON_INCREASING","ACCESSOR_TOO_LONG","ACCESSOR_TOTAL_OFFSET_ALIGNMENT","ACCESSOR_USAGE_OVERRIDE","ACCESSOR_VECTOR3_NON_UNIT","ACCESSOR_WEIGHTS_NEGATIVE","ACCESSOR_WEIGHTS_NON_NORMALIZED","ANIMATION_CHANNEL_TARGET_NODE_MATRIX","ANIMATION_CHANNEL_TARGET_NODE_WEIGHTS_NO_MORPHS","ANIMATION_DUPLICATE_TARGETS","ANIMATION_SAMPLER_ACCESSOR_WITH_BYTESTRIDE","ANIMATION_SAMPLER_INPUT_ACCESSOR_INVALID_FORMAT","ANIMATION_SAMPLER_INPUT_ACCESSOR_TOO_FEW_ELEMENTS","ANIMATION_SAMPLER_INPUT_ACCESSOR_WITHOUT_BOUNDS","ANIMATION_SAMPLER_OUTPUT_ACCESSOR_INVALID_COUNT","ANIMATION_SAMPLER_OUTPUT_ACCESSOR_INVALID_FORMAT","ARRAY_LENGTH_NOT_IN_LIST","ARRAY_TYPE_MISMATCH","ASSET_MIN_VERSION_GREATER_THAN_VERSION","BUFFER_BYTE_LENGTH_MISMATCH","BUFFER_DATA_URI_MIME_TYPE_INVALID","BUFFER_MISSING_GLB_DATA","BUFFER_VIEW_INVALID_BYTE_STRIDE","BUFFER_VIEW_TARGET_OVERRIDE","BUFFER_VIEW_TOO_BIG_BYTE_STRIDE","BUFFER_VIEW_TOO_LONG","CAMERA_XMAG_YMAG_ZERO","CAMERA_ZFAR_LEQUAL_ZNEAR","DUPLICATE_ELEMENTS","EMPTY_ENTITY","GLB_CHUNK_LENGTH_UNALIGNED","GLB_CHUNK_TOO_BIG","GLB_DUPLICATE_CHUNK","GLB_EMPTY_CHUNK","GLB_INVALID_MAGIC","GLB_INVALID_VERSION","GLB_LENGTH_MISMATCH","GLB_LENGTH_TOO_SMALL","GLB_UNEXPECTED_BIN_CHUNK","GLB_UNEXPECTED_END_OF_CHUNK_DATA","GLB_UNEXPECTED_END_OF_CHUNK_HEADER","GLB_UNEXPECTED_END_OF_HEADER","GLB_UNEXPECTED_FIRST_CHUNK","IMAGE_BUFFER_VIEW_WITH_BYTESTRIDE","IMAGE_DATA_INVALID","IMAGE_MIME_TYPE_INVALID","IMAGE_NON_ENABLED_MIME_TYPE","IMAGE_UNEXPECTED_EOS","INVALID_GL_VALUE","INVALID_IBM_ACCESSOR_COUNT","INVALID_INDEX","INVALID_JSON","INVALID_URI","IO_ERROR","KHR_ANIMATION_POINTER_ANIMATION_CHANNEL_TARGET_NODE","KHR_ANIMATION_POINTER_ANIMATION_CHANNEL_TARGET_PATH","KHR_LIGHTS_PUNCTUAL_LIGHT_SPOT_ANGLES","KHR_MATERIALS_VARIANTS_NON_UNIQUE_VARIANT","MESH_INVALID_WEIGHTS_COUNT","MESH_PRIMITIVES_UNEQUAL_TARGETS_COUNT","MESH_PRIMITIVE_ACCESSOR_UNALIGNED","MESH_PRIMITIVE_ACCESSOR_WITHOUT_BYTESTRIDE","MESH_PRIMITIVE_ATTRIBUTES_ACCESSOR_INVALID_FORMAT","MESH_PRIMITIVE_ATTRIBUTES_ACCESSOR_UNSIGNED_INT","MESH_PRIMITIVE_INDEXED_SEMANTIC_CONTINUITY","MESH_PRIMITIVE_INDICES_ACCESSOR_INVALID_FORMAT","MESH_PRIMITIVE_INDICES_ACCESSOR_WITH_BYTESTRIDE","MESH_PRIMITIVE_INVALID_ATTRIBUTE","MESH_PRIMITIVE_JOINTS_WEIGHTS_MISMATCH","MESH_PRIMITIVE_MORPH_TARGET_INVALID_ATTRIBUTE_COUNT","MESH_PRIMITIVE_MORPH_TARGET_NO_BASE_ACCESSOR","MESH_PRIMITIVE_NO_TANGENT_SPACE","MESH_PRIMITIVE_POSITION_ACCESSOR_WITHOUT_BOUNDS","MESH_PRIMITIVE_TOO_FEW_TEXCOORDS","MESH_PRIMITIVE_UNEQUAL_ACCESSOR_COUNT","NODE_LOOP","NODE_MATRIX_NON_TRS","NODE_MATRIX_TRS","NODE_PARENT_OVERRIDE","NODE_SKIN_NO_SCENE","NODE_SKIN_WITH_NON_SKINNED_MESH","NODE_WEIGHTS_INVALID","NON_REQUIRED_EXTENSION","ONE_OF_MISMATCH","PATTERN_MISMATCH","ROTATION_NON_UNIT","SCENE_NON_ROOT_NODE","SKIN_IBM_ACCESSOR_WITH_BYTESTRIDE","SKIN_IBM_INVALID_FORMAT","SKIN_NO_COMMON_ROOT","SKIN_SKELETON_INVALID","TEXTURE_INVALID_IMAGE_MIME_TYPE","TYPE_MISMATCH","UNDECLARED_EXTENSION","UNDEFINED_PROPERTY","UNEXPECTED_EXTENSION_OBJECT","UNKNOWN_ASSET_MAJOR_VERSION","UNRESOLVED_REFERENCE","UNSATISFIED_DEPENDENCY","UNUSED_EXTENSION_REQUIRED","VALUE_MULTIPLE_OF","VALUE_NOT_IN_RANGE"])
CODES.update('GLTF_'+c for c in VALIDATOR_CODES)
def validator_codes(message):
    try:
        data=json.loads(message)
        issues=data['issues']
        codes=sorted({'GLTF_'+m['code'] for m in issues['messages'] if m.get('severity')==0 and m.get('code') in VALIDATOR_CODES})
        return codes or ['GLTF_INVALID']
    except (ValueError,TypeError,KeyError,AttributeError):return ['GLTF_INVALID']
def classify(message):
    s=str(message).lower()
    for code,patterns in (
        ('CUDA_OOM',('out of memory','cuda_error_out_of_memory')),
        ('DENOISER_UNAVAILABLE',('without openimagedenoiser','no device available to denoise')),
        ('NUMPY_MISSING',("no module named 'numpy'",)),
        ('MODULE_MISSING',('modulenotfounderror','no module named')),
        ('GPU_UNAVAILABLE',('no requested gpu','cuda indisponible','cuda unavailable','no compatible device')),
        ('DIMENSION_FAILED',('dimensions outside tolerance','ground or centering invalid')),
        ('LICENSE_BLOCKED',('source hash mismatch','rights not confirmed','missing license','missing evidence','unsupported license')),
        ('KTX_FAILED',('ktx','basisu','toktx')),
        ('TIMEOUT',('timed out','budget exceeded','timeoutexpired')),
    ):
        if any(p in s for p in patterns):return code
    return 'COMMAND_FAILED'
def revision():
    try:
        r=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,timeout=10)
        value=r.stdout.strip()
        if r.returncode==0 and re.fullmatch('[0-9a-f]{40}',value):return value
    except (OSError,subprocess.SubprocessError):pass
    return 'unknown'
def normalize(stage,code,rev):
    return {'stage':stage if stage in STAGES else 'worker','code':code if code in CODES else 'UNKNOWN','revision':rev if re.fullmatch('[0-9a-f]{40}',str(rev)) else 'unknown'}
def record(stage,code,root=ROOT,rev=None):
    data=normalize(stage,code,revision() if rev is None else rev)
    key=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:16]
    folder=Path(root)/'local'/'incidents';folder.mkdir(parents=True,exist_ok=True)
    file=folder/(key+'.json')
    if not file.exists():
        fd,temp=tempfile.mkstemp(dir=folder,suffix='.tmp')
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(data,f)
            os.replace(temp,file)
        finally:
            Path(temp).unlink(missing_ok=True)
    return file
def gh(args):
    return subprocess.run(['gh',*args,'--repo',REPO],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30,env={**os.environ,'GH_PROMPT_DISABLED':'1'})
def flush(root=ROOT,send=gh):
    folder=Path(root)/'local'/'incidents'
    for file in sorted(folder.glob('*.json')):
        if file.with_suffix('.sent').exists():continue
        try:
            data=json.loads(file.read_text(encoding='utf-8-sig'))
            d=normalize(data.get('stage'),data.get('code'),data.get('revision'))
            key=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16]
            title=f"[ColorShift incident {key}] {d['stage']} / {d['code']}"
            # Search only titles; no local values except allowlisted fields and commit SHA.
            existing=send(['issue','list','--state','open','--search',key+' in:title','--limit','10','--json','title,url'])
            if existing.returncode!=0:continue
            match=next((x for x in json.loads(existing.stdout) if x.get('title')==title),None)
            if not match:
                body=f"Incident automatique ColorShift Windows.\n\n- Etape: {d['stage']}\n- Code: {d['code']}\n- Revision: {d['revision']}\n\nAucun resultat, fichier source, chemin local, jeton ni journal brut transmis. Examiner le code de cette revision et reproduire en CI. Les details restent sur le PC."
                result=send(['issue','create','--title',title,'--body',body])
                if result.returncode!=0:continue
            file.with_suffix('.sent').write_text('sent\n',encoding='utf-8')
        except (OSError,ValueError,TypeError,AttributeError,subprocess.SubprocessError):continue
    return sum(not p.with_suffix('.sent').exists() for p in folder.glob('*.json'))
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['flush','record']);p.add_argument('stage',nargs='?');p.add_argument('code',nargs='?');a=p.parse_args()
    if a.action=='record':record(a.stage,a.code)
    pending=flush()
    print(f'ColorShift incidents: {pending} pending locally.')
    return 0
if __name__=='__main__':raise SystemExit(main())
