"""Frozen T2/T3 interventions. Does not train or overwrite checkpoints."""
import argparse,random,tempfile,time
from pathlib import Path
import torch
import pilot_t3 as p
from pilot_t3 import compare,digest,read,save,require,e,ls

T3=Path('runs/pilot_t3')
OUT=Path('runs/graph_swap')

def mapping(keys):
    keys=sorted(keys)
    require(len(keys)>1 and len(set(keys))==len(keys),'Distinct validation tables required')
    random.Random(731).shuffle(keys)
    return dict(zip(keys,keys[1:]+keys[:1]))

class Route(torch.nn.Module):
    def __init__(self,net,kind,donor):
        super().__init__()
        self.net,self.kind,self.donor=net,kind,donor
    def forward(self,keys):
        return self.net([self.kind+'/'+self.donor.get(k,k) for k in keys])

def wrap(base):
    torch.manual_seed(42)
    base.config.use_cache=False
    return p.get_peft_model(base,p.LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,
                lora_dropout=.05,bias='none',target_modules=['q_proj','v_proj']))

@torch.no_grad()
def restore(root,model,net):
    state=torch.load(root/'resume.pt',map_location='cpu',weights_only=True,mmap=True)
    require(state['history'][-1]['epoch']==2 and state['history']==read(root/'metrics.json'),'Checkpoint history mismatch')
    weights=state['weights']
    params={k:v for k,v in model.named_parameters() if 'lora_' in k}
    params.update({'branch.'+k:v for k,v in net.named_parameters() if v.requires_grad})
    require(params.keys()==weights.keys(),'Unexpected parameter names')
    for k,v in params.items():
        require(v.shape==weights[k].shape,'Parameter shape mismatch '+k)
        v.copy_(weights[k])
    model.eval()
    net.eval()
    return state['signature']

def contrast(old,new):
    report=compare(old,new)
    report['raw_changed']=sum(x['prediction']!=y['prediction'] for x,y in zip(old,new))
    report['changed_correctness']=report['wins']+report['losses']
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','run'])
    parser.add_argument('--data',type=Path,default=Path.home()/'datasets/HiTab/data')
    parser.add_argument('--repo',type=Path,default=Path('../h2table'))
    a=parser.parse_args()
    a.out=OUT
    roots={'t2':p.T2,'t3':T3}
    for root in roots.values():
        require((root/'resume.pt').is_file(),'Missing checkpoint '+str(root))
        require(digest(read(root/'split.json'))==p.EXPECTED,'Changed split')
    train,val,tok,cfg,_=p.prepare(a)
    require(digest(read(OUT/'split.json'))==p.EXPECTED,'Local split mismatch')
    keys=[r['table_id'] for r in val]
    donors=mapping(keys)
    save(OUT/'donors.json',donors)
    saved={name:read(root/'predictions_2.json') for name,root in roots.items()}
    for name,rows in saved.items():
        require(len(rows)==len(val)==128 and sum(r['correct'] for r in rows)=={'t2':79,'t3':84}[name],'Wrong pilot')
        for r,x in zip(rows,val):
            require(all(r[k]==x[k] for k in ('id','table_id','gold')),'Pair mismatch')
            require(r['correct']==bool(e.exact_match(r['prediction'],r['gold'])) and
                    r['invalid']==(e.parse_prediction(r['prediction']) is None),'Changed scoring')
    prior=contrast(saved['t3'],saved['t2'])
    print('Existing T2 minus T3',prior)
    save(OUT/'existing_comparison.json',prior)
    idx,meta,old=p.graphs(a,train+val)
    shuffled=p.shuffle_index(a,train,val,idx)
    require(read(OUT/'shuffle_audit.json')==read(T3/'shuffle_audit.json'),'Graph hashes or audit differ')
    combined=dict(vocab=idx['vocab'],graphs={kind+'/'+k:src['graphs'][k]
                 for kind,src in [('aligned',idx),('shuffled',shuffled)] for k in keys})
    expected=read(p.PILOT/'qformer_smoke.json')['source_sha256']
    with tempfile.TemporaryDirectory() as tmp:
        p.cached_view(a,combined,meta,old,tmp)
        if a.action=='check':
            require(ls.load_code(a.repo,tmp,old)[-1]==expected,'Graph source changed')
            print('CPU checks passed')
            return
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 GPU required')
        a.device='cuda'
        net,sha,_=ls.branch(a,tmp,4096)
        require(sha==expected,'Graph source changed')
        base=p.AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],torch_dtype=torch.bfloat16,
            attn_implementation='sdpa',local_files_only=True,device_map={'':0})
        model=wrap(base)
        report=dict(primary='t2_aligned_minus_shuffled',metrics={},replay={},contrasts={},signatures={})
        for name,root in roots.items():
            report['signatures'][name]=restore(root,model,net)
            native='aligned' if name=='t2' else 'shuffled'
            alternate='shuffled' if name=='t2' else 'aligned'
            results={}
            for condition in [native,alternate,'other_table']:
                route=Route(net,native if condition=='other_table' else condition,
                            donors if condition=='other_table' else {})
                tag=name+'_'+condition
                start=time.monotonic()
                stats=p.evaluate(model,route,tok,val,OUT,tag,'cuda')
                stats.pop('epoch')
                stats['seconds']=round(time.monotonic()-start,2)
                report['metrics'][tag]=stats
                print(tag,stats,flush=True)
                results[condition]=read(OUT/f'predictions_{tag}.json')
                if condition==native:
                    replay=contrast(saved[name],results[native])
                    report['replay'][name]=replay
                    if replay['raw_changed']:
                        print('WARNING: native replay differs from saved outputs',replay,flush=True)
            report['contrasts'][name+'_aligned_minus_shuffled']=contrast(results['shuffled'],results['aligned'])
            report['contrasts'][name+'_native_minus_other_table']=contrast(results['other_table'],results[native])
            save(OUT/'report.json',report)
        print('Done',OUT/'report.json')
if __name__=='__main__':main()
