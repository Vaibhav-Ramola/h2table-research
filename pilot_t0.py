"""Paired HiTab pilot. Freeze sample IDs and batch order for subsequent arms."""
import argparse, random, json, time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM
import train_preflight as tr
from train_preflight import raw, read, digest, save, require, e

def split(rows):
    # Recreate the disposable overfit selection exactly.
    short=[r for r in rows if r['tokens']<=1024 and 1<len(r['answer_ids'])<=32]
    random.Random(42).shuffle(short)
    skip=list(dict.fromkeys(r['table_id'] for r in short))[:16]
    require(len(skip)==16,'Cannot reproduce overfit subset')
    pool=[r for r in rows if r['table_id'] not in skip and r['tokens']<=2048 and 1<len(r['answer_ids'])<=64]
    random.Random(2026).shuffle(pool)
    unique={}
    for r in pool: unique.setdefault(r['table_id'],r)
    require(len(unique)>=640,'Insufficient eligible tables')
    chosen=list(unique.values())[:640]
    return chosen[128:],chosen[:128],skip

def batches(train,epoch):
    order=sorted(train,key=lambda r:r['tokens'])
    pairs=[order[i:i+2] for i in range(0,len(order),2)]
    random.Random(42+epoch).shuffle(pairs)
    return pairs

def prepare(a):
    root=Path('runs/train_preflight')
    plan=read(root/'plan.json')
    require(e.digest(root/'train.jsonl')==plan['manifest'],'Manifest changed')
    train,val,skip=split(list(raw(root/'train.jsonl')))
    selected=train+val
    tids={r['table_id'] for r in selected}
    for s in ('dev','test'):
        require(not tids.intersection(str(r['table_id']) for r in raw(a.data/f'{s}_samples.jsonl')),'Overlap')
    source={str(r['id']):r for r in raw(a.data/'train_samples.jsonl') if str(r['table_id']) in tids}
    cfg=plan['cfg']
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'],local_files_only=True)
    table=tr.lookup(a)
    for r in selected:
        x=source[r['id']]
        t=table(r['table_id'])
        require(str(x['table_id'])==r['table_id'] and digest(t)==r['table_hash'],'Changed table')
        p,y=tr.ls.tokens(tok,dict(x,texts={'grid':e.make_table(t)[0]['grid']}),cfg['prompt'])
        require(p==r['prompt_ids'] and y==r['answer_ids'] and len(p)+len(y)+12==r['tokens'],'Changed tokens')
        r['gold']=x['answer']
    frozen=dict(manifest=plan['manifest'],cfg=cfg,excluded_overfit_tables=skip,
                train=[r['id'] for r in train],validation=[r['id'] for r in val],
                batch_order=[[[r['id'] for r in b] for b in batches(train,k)] for k in (1,2)])
    a.out.mkdir(exist_ok=True,parents=True)
    f=a.out/'split.json'
    if f.exists(): require(read(f)==frozen,'Existing split differs')
    else: save(f,frozen)
    print(json.dumps(dict(train=len(train),validation=len(val),tables=len(tids),
        mean_train_tokens=sum(r['tokens']-12 for r in train)/len(train),
        max_train_tokens=max(r['tokens']-12 for r in train),split_hash=digest(frozen)),indent=2))
    return train,val,tok,cfg,digest([frozen,e.digest(__file__),e.digest(e.__file__)])

@torch.no_grad()
def evaluate(model,tok,val,out,epoch,device):
    model.eval()
    path=out/f'predictions_{epoch}.json'
    preds=[]
    stop=tok.convert_tokens_to_ids('<|eot_id|>')
    for r in val:
        ids=torch.tensor([r['prompt_ids']],device=device)
        gen=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
            temperature=None,top_p=None,top_k=None,max_new_tokens=64,use_cache=True,
            pad_token_id=stop,eos_token_id=stop)[0,ids.size(1):]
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
                    loss=model(**tensors(pair,device),use_cache=False).loss
                    require(torch.isfinite(loss),'Nonfinite loss')
                    (loss*(n/count)).backward()
                    nll+=float(loss.detach())*n
                    total+=n
                norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
                clipped+=int(norm>1)
                opt.step()
                steps+=1
                if steps%16==0: print('epoch',epoch,'step',steps,'train NLL',round(nll/total,4),flush=True)
            opt.zero_grad(set_to_none=True)
            if device=='cuda': torch.cuda.synchronize()
            stats=dict(train_nll=nll/total,train_seconds=round(time.monotonic()-start,2),updates=steps,clipped=clipped)
        start=time.monotonic()
        stats.update(evaluate(model,tok,val,out,epoch,device))
        stats['eval_seconds']=round(time.monotonic()-start,2)
        if device=='cuda': stats['peak_GiB']=torch.cuda.max_memory_allocated()/2**30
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
    p.add_argument('--out',type=Path,default=Path('runs/pilot_t0'))
    a=p.parse_args()
    train,val,tok,cfg,sig=prepare(a)
    if a.action=='run':
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 GPU required')
        base=AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],torch_dtype=torch.bfloat16,
              attn_implementation='sdpa',local_files_only=True,device_map={'':0})
        run(base,tok,train,val,a.out,sig)
