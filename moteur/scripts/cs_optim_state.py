"""AdamW continuation stored in the same atomic checkpoint as its weights."""
import torch

def signature(model,optim):
    names={id(p):name for name,p in model.named_parameters()}
    return [[(names[id(p)],tuple(p.shape),str(p.dtype)) for p in g['params']] for g in optim.param_groups]

def pack_optim(model,optim):
    return {'schema':1,'kind':'AdamW','signature':signature(model,optim),'state':optim.state_dict()}

def expand_payload(model,optim,payload):
    """Match old parameters by name, shape and dtype, never by positional index."""
    if not isinstance(payload,dict) or payload.get('schema')!=1 or payload.get('kind')!='AdamW':return None
    try:
        current_sig=signature(model,optim)
        old_sig=payload['signature'];state=payload['state'];current=optim.state_dict()
        if len(old_sig)!=len(current_sig) or len(state['param_groups'])!=len(current_sig):return None
        mapped={};old_ids=set();old_names=set()
        for old,new,og,ng in zip(old_sig,current_sig,state['param_groups'],current['param_groups']):
            if len(old)!=len(og['params']) or len(new)!=len(ng['params']):return None
            if any(og.get(k)!=ng.get(k) for k in ('betas','eps','amsgrad','maximize')):return None
            index={entry[0]:(entry,i) for entry,i in zip(new,ng['params'])}
            for entry,i in zip(old,og['params']):
                name=entry[0]
                if name in old_names or i in old_ids or name not in index or index[name][0]!=entry:return None
                old_names.add(name);old_ids.add(i)
                if i in state['state']:mapped[index[name][1]]=state['state'][i]
        if set(state['state'])-old_ids:return None
        if sum(map(len,old_sig))>=sum(map(len,current_sig)):return None
        return {'schema':1,'kind':'AdamW','signature':current_sig,'state':{'state':mapped,'param_groups':current['param_groups']}}
    except (KeyError,TypeError,ValueError,AttributeError,IndexError):return None

def restore_optim(model,optim,payload,allow_expansion=False):
    """Only restore into a fresh optimizer, and reject incompatible states."""
    if not isinstance(payload,dict) or not payload:return False
    if optim.state:raise ValueError('Optimizer must be fresh before resume')
    initial=optim.state_dict()
    try:
        if not isinstance(payload,dict) or payload.get('schema')!=1 or payload.get('kind')!='AdamW':return False
        if payload.get('signature')!=signature(model,optim):
            if not allow_expansion:return False
            payload=expand_payload(model,optim,payload)
            if payload is None:return False
            print('Moments AdamW des parametres historiques repris ; nouvelles couches initialisees.',flush=True)
        state=payload['state']
        saved=state['param_groups']
        if len(saved)!=len(optim.param_groups):return False
        ids=[]
        for old,new in zip(saved,optim.param_groups):
            if len(old['params'])!=len(new['params']):return False
            # Keep the configured learning rate and algorithm options. Reject
            # changes to Adam's moment definition instead of silently mixing them.
            for k in ('betas','eps','amsgrad','maximize'):
                if old.get(k)!=new.get(k):return False
            for i,p in zip(old['params'],new['params']):
                ids.append(i)
                slot=state['state'].get(i)
                if slot is None:continue
                required=['exp_avg','exp_avg_sq']+(['max_exp_avg_sq'] if new.get('amsgrad') else [])
                if set(slot)!={'step',*required}:return False
                step=slot['step']
                if not isinstance(step,torch.Tensor) or step.numel()!=1 or not torch.isfinite(step).all() or step.item()<0:return False
                for name in required:
                    t=slot[name]
                    if not isinstance(t,torch.Tensor) or t.shape!=p.shape or t.dtype!=p.dtype or not torch.isfinite(t).all():return False
                    if name!='exp_avg' and (t<0).any():return False
        if len(set(ids))!=len(ids) or set(state['state'])-set(ids):return False
        groups=[{**current,'params':old['params']} for current,old in zip(initial['param_groups'],saved)]
        optim.load_state_dict({'state':state['state'],'param_groups':groups})
        return True
    except (KeyError,TypeError,ValueError,RuntimeError,AttributeError,IndexError,OverflowError) as e:
        optim.load_state_dict(initial)
        print('Etat optimiseur ignore : '+type(e).__name__,flush=True)
        return False
