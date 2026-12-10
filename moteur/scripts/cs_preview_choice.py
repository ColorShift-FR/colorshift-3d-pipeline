"""Preview selection only. Never change corpus splits or validation exercises."""
import json, random
from collections import defaultdict
from cs_common_vehicles import is_common

def read_choice(path):
    try:
        value=json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}

def choose_preview(rows,validation,training,request,previous,cycle):
    from photo.data_v5 import exercises,self_exercises
    groups=defaultdict(list)
    for row in rows:groups[row['group']].append(row)
    mode=request.get('mode','auto')
    token=request.get('id')
    selected=None
    if mode=='group':selected=request.get('group')
    elif mode=='next' and groups:
        if previous.get('request_id')==token and previous.get('group') in groups:
            selected=previous['group']
        else:
            options=[g for g in groups if g!=previous.get('group')]
            common=[g for g in options if is_common(g)]
            selected=random.Random(cycle).choice(sorted(common or options)) if options else None
    if selected in groups:
        pool=groups[selected];split=pool[0]['split']
        choices=exercises(pool,split,cycle,2,False) or self_exercises(pool,split,cycle,1)
        if choices:return choices[0],dict(request_id=token,group=selected,mode=mode,state='applied')
    # Rotate the diagnostic example, not the fixed validation set.
    options=validation or training
    if options:
        other=[ex for ex in options if ex[1]['group']!=previous.get('group')]
        options=other or options
        ex=options[cycle%len(options)]
        group=ex[1]['group']
    else:ex=None;group=None
    return ex,dict(request_id=token,group=group,mode=mode,state='unavailable' if mode!='auto' else 'applied')
