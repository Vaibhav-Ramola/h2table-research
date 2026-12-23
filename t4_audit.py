"""Audit T4 predictions and prefix sensitivity. No Llama weights, fitting or downloads."""
import argparse, json, tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
import pilot_t4 as t
from pilot_t4 import p,read,save,require,digest,hp,ls,e

ROOT=t.OUT
OUT=Path('runs/t4_audit')

def predictions(split):
    rows={}
    for mode in ('2','native','off','donor'):
        data=read(ROOT/f'predictions_{mode}.json')
        require([x['id'] for x in data]==split['validation'],'Validation order changed')
        rows[mode]=data
    base=rows['native']
    def changes(mode,key):
        p.compare(base,rows[mode])
        return {x['id'] for x,y in zip(base,rows[mode]) if x[key]!=y[key]}
    replay=changes('2','prediction')
    result={'replay_raw_changes':len(replay)}
    details=[]
    for mode in ('donor','off'):
        changed=changes(mode,'prediction')
        result[mode]=dict(raw_changed=len(changed),also_replay=len(changed & replay),
                          outside_replay=len(changed-replay),correctness_changed=len(changes(mode,'correct')))
    for i,x in enumerate(base):
        if any(v[i]['prediction']!=x['prediction'] for v in rows.values()):
            details.append(dict(id=x['id'],gold=x['gold'],outputs={k:v[i]['prediction'] for k,v in rows.items()}))
    save(OUT/'changes.json',details)
    return result

def bank(folder,key,n):
    require(read(folder/'model.json')['key']==key,'Cache key changed')
    b=torch.cat([torch.load(folder/f'block_{i}.pt',weights_only=True,map_location='cpu') for i in range(0,n,256)])
    require(b.shape==(n,1024) and (b.norm(dim=1)-1).abs().max()<1e-4,'Invalid cache')
    return b

def measure(x,y):
    x,y=x.flatten(1).float(),y.flatten(1).float()
    delta=(x-y).norm(dim=1)/x.norm(dim=1).clamp_min(1e-12)
    return dict(relative_l2=float((x-y).norm()/x.norm().clamp_min(1e-12)),
                median_relative_l2=float(delta.quantile(.5)),p90_relative_l2=float(delta.quantile(.9)),
                cosine=float(torch.nn.functional.cosine_similarity(x,y).mean()))

@torch.no_grad()
def probe(net,control,keys):
    net.eval()
    values={}
    for mode in ('native','donor','off'):
        control.mode=mode
        pairs=[net([k]) for k in keys]
        z,x=[torch.cat(part).cpu() for part in zip(*pairs)]
        values[mode]={'qformer':z,'projected':x,'bf16':x.bfloat16()}
    return {mode:{k:measure(x,values[mode][k]) for k,x in values['native'].items()}
            for mode in ('donor','off')}

@torch.no_grad()
def load(net,weights):
    params={'branch.'+k:v for k,v in net.named_parameters() if v.requires_grad}
    require(set(params)=={k for k in weights if k.startswith('branch.')},'Graph parameters differ')
    for k,v in params.items():
        require(v.shape==weights[k].shape,'Shape mismatch')
        v.copy_(weights[k])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--repo',type=Path,default=Path('../h2table'))
    parser.add_argument('--data',type=Path,default=Path.home()/'datasets/HiTab/data')
    parser.add_argument('--predictions-only',action='store_true')
    a=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    split=read(ROOT/'split.json')
    require(digest(split)==p.EXPECTED,'Unexpected pilot split')
    result={'predictions':predictions(split)}
    print(json.dumps(result,indent=2),flush=True)
    save(OUT/'overlap.json',result)
    if a.predictions_only:return
    src={str(x['id']):x for x in p.raw(a.data/'train_samples.jsonl')}
    def tid(i):return str(src[i]['table_id'])
    questions={tid(i):src[i]['question'] for i in split['train']+split['validation']}
    keys=[tid(i) for i in split['validation']]
    donors=read(ROOT/'validation_donors.json')
    require(len(questions)==640 and donors==t.donor_map([dict(table_id=k) for k in keys],questions,731),'Donors changed')
    meta=dict(key=read(Path('runs/pilot_t3/shuffle_audit.json'))['original_hash'],
              model=hp.MODEL,revision=read(p.PILOT/'model.json')['revision'])
    a.cache=Path('runs/graph_cache')/digest(meta)[:16]
    idx=read(a.cache/'index.json')
    require(digest(idx)==meta['key'],'Index mismatch')
    b=bank(a.cache,meta['key'],len(idx['vocab']))
    labels=list(dict.fromkeys(questions.values()))
    qkey=digest([labels,hp.MODEL,meta['revision']])
    lookup=dict(zip(labels,bank(ROOT/'questions'/qkey[:16],qkey,len(labels))))
    scores={mode:{k:t.relevance(idx['graphs'][k],b,lookup[questions[d[k]]]) for k in keys}
            for mode,d in [('native',{k:k for k in keys}),('donor',donors)]}
    with tempfile.TemporaryDirectory() as tmp:
        net,sha,_=ls.branch(a,tmp,4096)
        require(sha==read(p.PILOT/'qformer_smoke.json')['source_sha256'],'Source changed')
        control=t.Bias(net,scores)
        result.update(n=len(keys),device=a.device,scale=t.SCALE)
        print('Measuring initial branch',flush=True)
        result['initial']=probe(net,control,keys)
        state=torch.load(ROOT/'resume.pt',weights_only=True,map_location='cpu',mmap=True)
        require(state['history']==read(ROOT/'metrics.json') and state['history'][-1]['epoch']==2,'Wrong checkpoint')
        load(net,state['weights'])
        result['signature']=state['signature']
        print('Measuring trained branch',flush=True)
        result['trained']=probe(net,control,keys)
    save(OUT/'report.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
