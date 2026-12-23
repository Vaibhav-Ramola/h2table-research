"""T1: shared 12-token prefix + LoRA. Use the frozen T0 split and predictions."""
import math
import argparse, random, json, time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM
import train_preflight as tr
from train_preflight import raw, read, digest, save, require, e

from pilot_t0 import prepare,batches
T0=Path('runs/pilot_t0')
EXPECTED='a4e20552fdf717fb2eba4d6436b336441ee0e1fb1cc9d8e208b3482613e3a7a3'

def compare(old,new):
    require(len(old)==len(new)>0,'Pair count')
    def status(r):
        return 'correct' if r['correct'] else 'invalid' if r['invalid'] else 'wrong'
    transitions={}
    for a,b in zip(old,new):
        require(all(a[k]==b[k] for k in ('id','table_id','gold')),'Pair mismatch')
        key=status(a)+' -> '+status(b)
        transitions[key]=transitions.get(key,0)+1
    w=sum(b['correct'] and not a['correct'] for a,b in zip(old,new))
    l=sum(a['correct'] and not b['correct'] for a,b in zip(old,new))
    n=w+l
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
    return dict(effect_pp=100*(w-l)/len(old),wins=w,losses=l,exact_mcnemar_p=p,transitions=transitions)

def audit(val):
    require(digest(read(T0/'split.json'))==EXPECTED,'Wrong T0 split')
    ref=[read(T0/f'predictions_{i}.json') for i in range(3)]
    for i,rows in enumerate(ref):
        require(len(rows)==len(val)==128 and len({r['table_id'] for r in rows})==128,'Unexpected validation size')
        for r,x in zip(rows,val):
            require(all(r[k]==x[k] for k in ('id','table_id','gold')),'Validation mismatch')
            require(r['correct']==bool(e.exact_match(r['prediction'],x['gold'])) and
                    r['invalid']==(e.parse_prediction(r['prediction']) is None),'Scoring changed')
        require(sum(x['correct'] for x in rows)==[65,54,60][i],'Unexpected baseline scores')
    print('T0 epoch 2 vs zero shot',json.dumps(compare(ref[0],ref[2])),flush=True)
    return ref

def inject(model,prefix,input_ids,attention_mask,labels=None):
    x=model.get_input_embeddings()(input_ids)
    p=prefix.to(x.dtype).expand(x.size(0),-1,-1)
    def insert(t,v):return torch.cat((t[:,:1],v,t[:,1:]),dim=1)
    mask=insert(attention_mask,attention_mask.new_ones(p.shape[:2]))
    kw=dict(inputs_embeds=insert(x,p),attention_mask=mask)
    if labels is not None:
        kw['labels']=insert(labels,labels.new_full(p.shape[:2],-100))
    return kw

@torch.no_grad()
def evaluate(model,prefix,tok,val,out,epoch,device):
    model.eval()
    path=out/f'predictions_{epoch}.json'
    preds=[]
    stop=tok.convert_tokens_to_ids('<|eot_id|>')
    for r in val:
        ids=torch.tensor([r['prompt_ids']],device=device)
        gen=model.generate(**inject(model,prefix,ids,torch.ones_like(ids)),do_sample=False,
            temperature=None,top_p=None,top_k=None,max_new_tokens=64,use_cache=True,
            pad_token_id=stop,eos_token_id=stop)[0]
        text=tok.decode(gen,skip_special_tokens=True).strip()
        preds.append(dict(id=r['id'],table_id=r['table_id'],gold=r['gold'],prediction=text,
             correct=bool(e.exact_match(text,r['gold'])),invalid=e.parse_prediction(text) is None,
             generated_tokens=len(gen),ended_eot=int(gen[-1])==stop))
    save(path,preds)
    baseline=read(out/'predictions_0.json')
    require([x['id'] for x in baseline]==[x['id'] for x in preds],'Baseline mismatch')
    return dict(epoch=epoch,n=len(val),accuracy=sum(x['correct'] for x in preds)/len(val),
        invalid=sum(x['invalid'] for x in preds),wins=sum(y['correct'] and not x['correct'] for x,y in zip(baseline,preds)),
        losses=sum(x['correct'] and not y['correct'] for x,y in zip(baseline,preds)))

def tensors(pair,device):
    n=max(r['tokens']-12 for r in pair)
    ids=torch.zeros(len(pair),n,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    labels=torch.full_like(ids,-100)
    for i,r in enumerate(pair):
        p,y=r['prompt_ids'],r['answer_ids']
        m=len(p)+len(y)
        ids[i,:m]=torch.tensor(p+y,device=device)
        mask[i,:m]=1
        labels[i,len(p):m]=ids[i,len(p):m]
    return dict(input_ids=ids,attention_mask=mask,labels=labels)

def run(base,tok,train,val,out,sig,device='cuda'):
    torch.manual_seed(42)
    base.config.use_cache=False
    model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,lora_dropout=.05,
                 bias='none',target_modules=['q_proj','v_proj']))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    require(params and all('lora_' in k for k in params),'Unexpected trainable parameters')
    # Sample frozen vocabulary vectors once, independently of examples and labels.
    weight=model.get_input_embeddings().weight
    ids=torch.randint(min(128000,weight.size(0)),(12,),generator=torch.Generator().manual_seed(2026))
    prefix=torch.nn.Parameter(weight.detach().index_select(0,ids.to(weight.device)).float().unsqueeze(0))
    initial=prefix.detach().clone()
    params['static_prefix']=prefix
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
    for epoch in range(len(history),3):
        stats={}
        if epoch:
            torch.manual_seed(42+epoch)
            model.train()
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
                    loss=model(**inject(model,prefix,**tensors(pair,device)),use_cache=False).loss
                    require(torch.isfinite(loss),'Nonfinite loss')
                    (loss*(n/count)).backward()
                    nll+=float(loss.detach())*n
                    total+=n
                norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
                clipped+=int(norm>1)
                if epoch==1 and steps==0:
                    require(prefix.grad is not None and prefix.grad.norm()>0,'No prefix gradient')
                opt.step()
                if epoch==1 and steps==0:
                    require(not torch.equal(initial,prefix),'Prefix unchanged')
                steps+=1
                if steps%16==0: print('epoch',epoch,'step',steps,'train NLL',round(nll/total,4),flush=True)
            opt.zero_grad(set_to_none=True)
            if device=='cuda': torch.cuda.synchronize()
            stats=dict(train_nll=nll/total,train_seconds=round(time.monotonic()-start,2),updates=steps,clipped=clipped)
        start=time.monotonic()
        stats.update(evaluate(model,prefix,tok,val,out,epoch,device))
        stats['eval_seconds']=round(time.monotonic()-start,2)
        if device=='cuda': stats['peak_GiB']=torch.cuda.max_memory_allocated()/2**30
        stats['prefix_delta_norm']=float((prefix.detach()-initial).norm())
        history.append(stats)
        print(json.dumps(stats),flush=True)
        tmp=ck.with_suffix('.tmp')
        torch.save(dict(signature=sig,history=history,weights={k:v.detach() for k,v in params.items()},
                        optimizer=opt.state_dict()),tmp)
        tmp.replace(ck)
        save(out/'metrics.json',history)
    print('Completed',out/'metrics.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','run'])
    p.add_argument('--data',type=Path,default=Path.home()/'datasets/HiTab/data')
    p.add_argument('--out',type=Path,default=Path('runs/pilot_t1'))
    a=p.parse_args()
    require(a.out.resolve()!=T0.resolve(),'Use a separate T1 directory')
    require(digest(read(T0/'split.json'))==EXPECTED,'Wrong T0 split')
    train,val,tok,cfg,sig=prepare(a)
    require(read(a.out/'split.json')==read(T0/'split.json'),'Split or order mismatch')
    ref=audit(val)
    sig=digest([sig,e.digest(__file__),ref])
    if a.action=='run':
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 GPU required')
        base=AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],torch_dtype=torch.bfloat16,
              attn_implementation='sdpa',local_files_only=True,device_map={'':0})
        run(base,tok,train,val,a.out,sig)

        results={f't1_minus_t0_epoch_{i}':compare(ref[i],read(a.out/f'predictions_{i}.json')) for i in range(3)}
        results['t1_final_minus_zero_shot']=compare(ref[0],read(a.out/'predictions_2.json'))
        save(a.out/'comparisons.json',results)
        print(json.dumps(results,indent=2))
