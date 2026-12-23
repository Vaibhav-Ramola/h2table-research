"""T4: frozen question relevance bias in Q-Former cross-attention. Single-process pilot."""
import argparse, tempfile, json, random
from pathlib import Path
from types import SimpleNamespace
import torch
import pilot_t3 as p
from pilot_t3 import hp,ls,read,save,require,digest,e,compare

OUT=Path('runs/pilot_t4')
SCALE=6.0

def relevance(g,bank,question):
    # Upstream memory order: headers (including root), then body cells.
    h=bank[g['t']] @ question
    c=bank[g['s']] @ question
    i,j=torch.as_tensor(g['I'],dtype=torch.long).T
    linked=torch.zeros_like(c).index_add_(0,i,h[j])
    n=torch.bincount(i,minlength=len(c))
    cell=torch.where(n>0,0.5*(c+linked/n.clamp_min(1)),c)
    score=torch.cat((h,cell))
    return SCALE*(score-score.mean())

class Bias:
    """Supply a finite additive attention logit per real key and -inf on padding."""
    def __init__(self,net,scores):
        self.mode='native'
        self.scores=scores
        self.keys=None
        self.calls=0
        net.register_forward_pre_hook(self.select)
        net.qformer.decoder.register_forward_pre_hook(self.apply,with_kwargs=True)
    def select(self,module,args):
        self.keys=args[0]
    def apply(self,module,args,kw):
        self.calls+=1
        if self.mode=='off': return
        mem=kw['memory']
        pad=kw['memory_key_padding_mask']
        bias=torch.nn.utils.rnn.pad_sequence([self.scores[self.mode][k] for k in self.keys],
                            batch_first=True,padding_value=float('-inf')).to(mem)
        require(bias.shape==pad.shape and torch.equal(torch.isneginf(bias),pad),'Incorrect graph mask')
        kw['memory_key_padding_mask']=bias
        return args,kw

@torch.no_grad()
def verify(net,scores,keys):
    net.eval()
    baseline=net(keys)[1]
    control=Bias(net,scores)
    control.mode='off'
    off=net(keys)[1]
    control.mode='donor'
    donor=net(keys)[1]
    control.mode='native'
    real=net(keys)[1]
    single=net(keys[:1])[1]
    require(control.calls==4,'Decoder hook not reached')
    def rel(x,y):return float((x-y).norm()/y.norm().clamp_min(1e-12))
    report=dict(off_vs_original=rel(off,baseline),native_vs_off=rel(real,off),
                native_vs_donor=rel(real,donor),single_vs_batched=rel(single,real[:1]))
    require(report['off_vs_original']<1e-4 and report['single_vs_batched']<1e-4,'Batch mismatch')
    require(report['native_vs_donor']>1e-6 and report['native_vs_off']>1e-6,'Inactive question bias')
    return control,report

def question_bank(a,questions,meta):
    labels=list(dict.fromkeys(questions.values()))
    key=digest([labels,hp.MODEL,meta['revision']])
    folder=OUT/'questions'/key[:16]
    folder.mkdir(parents=True,exist_ok=True)
    cfg=dict(key=key,revision=meta['revision'],model=hp.MODEL)
    if (folder/'model.json').exists():require(read(folder/'model.json')==cfg,'Wrong question cache')
    save(folder/'model.json',cfg)
    b=SimpleNamespace(folder=folder,batch=16,revision=meta['revision'],device=a.device)
    vectors,_=hp.cache(b,dict(vocab=labels),key)
    lookup=dict(zip(labels,vectors))
    return {k:lookup[q] for k,q in questions.items()}

def donor_map(rows,questions,seed):
    keys=sorted(r['table_id'] for r in rows)
    rng=random.Random(seed)
    targets=keys.copy()
    for _ in range(1000):
        rng.shuffle(targets)
        if all(questions[k]!=questions[v] for k,v in zip(keys,targets)):
            return dict(zip(keys,targets))
    raise ValueError('Could not construct distinct donor questions')

from pilot_t3 import get_peft_model,LoraConfig,batches,inject,tensors,evaluate,time

def run(base,net,tok,train,val,out,sig,device='cuda'):
    torch.manual_seed(42)
    base.config.use_cache=False
    model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,lora_dropout=.05,
                 bias='none',target_modules=['q_proj','v_proj']))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    require(params and all('lora_' in k for k in params),'Unexpected trainable parameters')
    params.update({'branch.'+k:v for k,v in net.named_parameters() if v.requires_grad})
    query=net.qformer.query_tokens
    initial=query.detach().clone()
    opt=torch.optim.AdamW(params.values(),lr=1e-5,betas=(.9,.95),weight_decay=.05,foreach=False)
    ck=out/'resume.pt'
    history=[]
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        require(state['signature']==sig,'Checkpoint mismatch')
        with torch.no_grad():
            for k,v in params.items(): v.copy_(state['weights'][k])
        opt.load_state_dict(state['optimizer'])
        history=state['history']
        del state
        save(out/'metrics.json',history)
    for epoch in range(1+len(history),3):
        stats={}
        if epoch:
            torch.manual_seed(42+epoch)
            model.train()
            net.train()
            norms=[]
            pairs=batches(train,epoch)
            start=time.monotonic()
            total=clipped=steps=0
            nll=0.
            for i in range(0,len(pairs),4):
                block=pairs[i:i+4]
                count=sum(len(r['answer_ids']) for pair in block for r in pair)
                opt.zero_grad(set_to_none=True)
                for pair in block:
                    n=sum(len(r['answer_ids']) for r in pair)
                    prefix=net([r["table_id"] for r in pair])[1]
                    loss=model(**inject(model,prefix,**tensors(pair,device)),use_cache=False).loss
                    require(torch.isfinite(loss),'Nonfinite loss')
                    (loss*(n/count)).backward()
                    nll+=float(loss.detach())*n
                    total+=n
                norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
                norms.append(float(norm))
                clipped+=int(norm>1)
                if epoch==1 and steps==0:
                    require(query.grad is not None and query.grad.norm()>0,'No query gradient')
                    for part in ('graph_encoder','projector','lora_B'):
                        require(any(part in k and v.grad is not None and v.grad.norm()>0 for k,v in params.items()),'No gradient '+part)
                opt.step()
                if epoch==1 and steps==0:
                    require(not torch.equal(initial,query),'Queries unchanged')
                steps+=1
                if steps%16==0: print('epoch',epoch,'step',steps,'train NLL',round(nll/total,4),flush=True)
            opt.zero_grad(set_to_none=True)
            if device=='cuda': torch.cuda.synchronize()
            stats=dict(train_nll=nll/total,train_seconds=round(time.monotonic()-start,2),updates=steps,clipped=clipped,max_preclip=max(norms),mean_preclip=sum(norms)/len(norms))
        start=time.monotonic()
        stats.update(evaluate(model,net,tok,val,out,epoch,device))
        stats['eval_seconds']=round(time.monotonic()-start,2)
        if device=='cuda': stats['peak_GiB']=torch.cuda.max_memory_allocated()/2**30
        stats['query_delta_norm']=float((query.detach()-initial).norm())
        history.append(stats)
        print(json.dumps(stats),flush=True)
        tmp=ck.with_suffix('.tmp')
        torch.save(dict(signature=sig,history=history,weights={k:v.detach() for k,v in params.items()},
                        optimizer=opt.state_dict()),tmp)
        tmp.replace(ck)
        save(out/'metrics.json',history)
    print('Completed',out/'metrics.json')
    return model

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','run'])
    parser.add_argument('--data',type=Path,default=Path.home()/'datasets/HiTab/data')
    parser.add_argument('--repo',type=Path,default=Path('../h2table'))
    a=parser.parse_args()
    a.out=OUT
    train,val,tok,cfg,sig=p.prepare(a)
    require(digest(read(OUT/'split.json'))==p.EXPECTED,'Pilot split mismatch')
    roots={'t2':p.T2,'t3':Path('runs/pilot_t3')}
    refs={}
    for name,root in roots.items():
        require(read(root/'split.json')==read(OUT/'split.json'),'Batch order mismatch')
        rows=read(root/'predictions_2.json')
        require(len(rows)==len(val)==128 and sum(x['correct'] for x in rows)==dict(t2=79,t3=84)[name],'Baseline mismatch')
        for r,x in zip(rows,val):
            require(all(r[k]==x[k] for k in ('id','table_id','gold')),'Pair mismatch')
            require(r['correct']==bool(e.exact_match(r['prediction'],r['gold'])) and
                    r['invalid']==(e.parse_prediction(r['prediction']) is None),'Scoring changed')
        refs[name]=rows
    raw={str(x['id']):x['question'] for x in p.raw(a.data/'train_samples.jsonl')}
    questions={r['table_id']:raw[r['id']] for r in train+val}
    require(len(questions)==640 and all(q.strip() for q in questions.values()),'Expected one question per table')
    donors=donor_map(val,questions,731)
    save(OUT/'validation_donors.json',donors)
    idx,meta,old=p.graphs(a,train+val)
    require(meta['key']==read(roots['t3']/'shuffle_audit.json')['original_hash'],'Graph changed')
    expected=read(p.PILOT/'qformer_smoke.json')['source_sha256']
    with tempfile.TemporaryDirectory() as tmp:
        if a.action=='check':
            require(ls.load_code(a.repo,tmp,old)[-1]==expected,'Source changed')
            print('CPU checks passed. Questions:',len(questions),'scale:',SCALE)
            return
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA required')
        a.device='cuda'
        a.batch=32
        bank,_=hp.cache(a,idx,meta['key'])
        vectors=question_bank(a,questions,meta)
        graphs=idx['graphs']
        scores={'native':{k:relevance(g,bank,vectors[k]) for k,g in graphs.items()},
                'donor':{k:relevance(graphs[k],bank,vectors[d]) for k,d in donors.items()}}
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        net,sha,_=ls.branch(a,tmp,4096)
        require(sha==expected,'Source changed')
        keys=sorted(donors,key=lambda k:len(scores['native'][k]))
        control,checks=verify(net,scores,[keys[0],keys[-1]])
        print('Pretraining checks',checks,flush=True)
        save(OUT/'checks.json',checks)
        sig=digest([sig,e.digest(__file__),e.digest(p.__file__),e.digest(ls.__file__),e.digest(hp.__file__),
                    sha,meta,old['config'],old['source_hashes'],questions,donors,refs])
        base=p.AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],
                attn_implementation='sdpa',local_files_only=True,device_map={'':0},torch_dtype=torch.bfloat16)
        model=run(base,net,tok,train,val,OUT,sig)
        final=read(OUT/'predictions_2.json')
        results=dict(primary='t4_minus_t2',t4_minus_t2=compare(refs['t2'],final),
                     t4_minus_t3=compare(refs['t3'],final))
        for mode in ('native','donor','off'):
            control.mode=mode
            p.evaluate(model,net,tok,val,OUT,mode,a.device)
            other=read(OUT/f'predictions_{mode}.json')
            if mode=='native':replay=other
            target=final if mode=='native' else replay
            result=compare(other,target)
            result['raw_changed']=sum(x['prediction']!=y['prediction'] for x,y in zip(other,target))
            result['control_accuracy']=sum(x['correct'] for x in other)/len(other)
            results['final_minus_replay' if mode=='native' else 'native_minus_'+mode]=result
            save(OUT/'comparisons.json',results)
        print(json.dumps(results,indent=2))

if __name__=='__main__':main()
