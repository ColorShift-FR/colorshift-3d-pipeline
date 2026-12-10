"""AdamW continuation stored in the same atomic checkpoint as its weights."""
import torch

def signature(model,optim):
    names={id(p):name for name,p in model.named_parameters()}
    return [[(names[id(p)],tuple(p.shape),str(p.dtype)) for p in g['params']] for g in optim.param_groups]

def pack_optim(model,optim):
    return {'schema':1,'kind':'AdamW','signature':signature(model,optim),'state':optim.state_dict()}

def restore_optim(model,optim,payload):
    """Only restore into a fresh optimizer, and reject incompatible states."""
    if not isinstance(payload,dict) or not payload:return False
    if optim.state:raise ValueError('Optimizer must be fresh before resume')
    initial=optim.state_dict()
    try:
        if not isinstance(payload,dict) or payload.get('schema')!=1 or payload.get('kind')!='AdamW':return False
        if payload.get('signature')!=signature(model,optim):return False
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
