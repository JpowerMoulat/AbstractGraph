import json,glob,re,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
LOG=str(HERE.parent/'logs')+'/'; RES=str(HERE.parent/'results')+'/'
L={'qwen3.7-flash':'Q','deepseek-v4.1-flash':'D','claude-haiku-5-5':'H','gpt-6.1-sol':'G'}
order=['pattern_summary','task_extraction','pattern_merge','prompt_engineering','transformation']
GAP=900
def meta(f):
    for l in open(f):
        e=json.loads(l)
        if e['event']=='run_start': return e
def chain(system,seed):
    out=[]
    for f in sorted(glob.glob(LOG+f'{system}_unidm_dt_2026112*.jsonl')):
        if f.endswith('_dry.jsonl'): continue
        m=meta(f)
        if not m or m.get('dry_run'): continue
        s=m['args'].get('seed',42) if system=='ebocs' or True else None
        if s!=seed: continue
        if m['args'].get('fresh'): out=[]  # a --fresh run discarded the cache, so earlier attempts are not part of it
        out.append(f)
    return out
def events(files):
    t=0.0; cum=0.0; res=[]  # (active_min, cum_cost, event)
    for f in files:
        prev=None; n=0; c0=0
        for l in open(f):
            e=json.loads(l)
            ts=e['elapsed_s']
            if prev is not None:
                g=ts-prev
                if g<GAP: t+=g
            prev=ts
            if e['event']=='llm_call': cum+=e['cost_usd'] or 0; n+=1
            res.append((t/60,cum,e,os.path.basename(f)))
        if n==0: pass
    return res
def real(files):  # drop logs without paid calls
    keep=[]
    for f in files:
        c=sum(json.loads(l).get('cost_usd') or 0 for l in open(f) if '"llm_call"' in l)
        if c>0: keep.append(f)
    return keep
if __name__=='__main__':
    for seed in (42,43,44):
        for system in ('scope','ebocs'):
            fs=real(chain(system,seed)); ev=events(fs)
            print(seed,system,[(os.path.basename(f)[-20:-6]) for f in fs],'active min',round(ev[-1][0],1),'cum cost',round(ev[-1][1],2))
