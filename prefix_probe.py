"""Read-only T2 checkpoint probe. Outputs are isolated from training and graph_swap."""
import argparse, tempfile, time, json
from pathlib import Path
import torch
import graph_swap as sw
from graph_swap import p, read, save, require, digest, contrast, ls

OUT=Path('runs/prefix_probe')

def overlap():
    reports={}
    for name,root,native,alt in [('t2',p.T2,'aligned','shuffled'),('t3',sw.T3,'shuffled','aligned')]:
        original=read(root/'predictions_2.json')
        def load(kind):return read(sw.OUT/f'predictions_{name}_{kind}.json')
        base=load(native)
        require(len(base)==128,'Expected pilot validation data')
        def diff(rows):
            p.compare(base,rows)
            return {k:{r['id'] for r,t in zip(base,rows) if r[k]!=t[k]} for k in ['prediction','correct']}
        replay=diff(original)
        reports[name]={}
        for kind in [alt,'other_table']:
            change=diff(load(kind))
            reports[name][kind]={k:dict(changed=len(ids),also_changed_in_replay=len(ids & replay[k]),
                changed_outside_replay=len(ids-replay[k])) for k,ids in change.items()}
    save(OUT/'overlap.json',reports)
    print(json.dumps(reports,indent=2))

class Fixed(torch.nn.Module):
    def __init__(self,prefix):
        super().__init__()
        self.prefix=prefix
    def forward(self,keys):
        return None,self.prefix.expand(len(keys),-1,-1)

@torch.no_grad()
def probe(model,net,tok,train,val,out,device):
    model.eval()
    net.eval()
    ids=[r['table_id'] for r in train]
    require(set(ids).isdisjoint(r['table_id'] for r in val),'Table overlap')
    # Aggregate each learned query slot over train tables only.
    mean=None
    for k in ids:
        x=net([k])[1].float()
        if mean is None: mean=torch.zeros_like(x)
        mean.add_(x)
    mean.div_(len(ids))
    require(torch.isfinite(mean).all() and mean.norm()>0,'Invalid train mean')
    donors=sw.mapping([r['table_id'] for r in val])
    z=torch.cat([net([r['table_id']])[1].float() for r in val])
    other=torch.cat([net([donors[r['table_id']]])[1].float() for r in val])
    dtype=model.get_input_embeddings().weight.dtype
    def distance(t):
        return dict(relative_l2=float((z-t).norm()/z.norm().clamp_min(1e-12)),
                    cosine=float(torch.nn.functional.cosine_similarity(z.flatten(1),t.expand_as(z).flatten(1)).mean()),
                    fraction_different_after_cast=float((z.to(dtype)!=t.to(dtype)).float().mean()))
    report=dict(primary='native_minus_train_mean',geometry=dict(train_mean=distance(mean),
        other_table=distance(other),input_dtype=str(dtype)),metrics={},contrasts={})
    predictions={}
    for label,branch in [('native',net),('repeat',net),('train_mean',Fixed(mean)),('removed',Fixed(mean[:,:0]))]:
        start=time.monotonic()
        stats=p.evaluate(model,branch,tok,val,out,label,device)
        stats.pop('epoch')
        stats['seconds']=round(time.monotonic()-start,2)
        print(label,stats,flush=True)
        report['metrics'][label]=stats
        predictions[label]=read(out/f'predictions_{label}.json')
        if label!='native':
            report['contrasts']['native_minus_'+label]=contrast(predictions[label],predictions['native'])
        save(out/'report.json',report)
    return report,predictions['native']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','run'])
    parser.add_argument('--repo',type=Path,default=Path('../h2table'))
    parser.add_argument('--data',type=Path,default=Path.home()/'datasets/HiTab/data')
    a=parser.parse_args()
    a.out=OUT
    OUT.mkdir(parents=True,exist_ok=True)
    overlap()
    if a.action=='check':return
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA required')
    train,val,tok,cfg,_=p.prepare(a)
    require(digest(read(OUT/'split.json'))==p.EXPECTED,'Changed split')
    idx,meta,old=p.graphs(a,train+val)
    require(meta['key']==read(sw.T3/'shuffle_audit.json')['original_hash'],'Graph mismatch')
    a.device='cuda'
    with tempfile.TemporaryDirectory() as tmp:
        net,sha,_=ls.branch(a,tmp,4096)
        require(sha==read(p.PILOT/'qformer_smoke.json')['source_sha256'],'Source changed')
        base=p.AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],
             attn_implementation='sdpa',local_files_only=True,device_map={'':0},torch_dtype=torch.bfloat16)
        model=sw.wrap(base)
        sig=sw.restore(p.T2,model,net)
        require(sig==read(sw.OUT/'report.json')['signatures']['t2'],'T2 signature mismatch')
        report,native=probe(model,net,tok,train,val,OUT,a.device)
        report['replay_vs_swap']=contrast(read(sw.OUT/'predictions_t2_aligned.json'),native)
        report['replay_vs_original']=contrast(read(p.T2/'predictions_2.json'),native)
        report['signature']=sig
        save(OUT/'report.json',report)
        print(json.dumps(report,indent=2))
        
if __name__=='__main__':main()
