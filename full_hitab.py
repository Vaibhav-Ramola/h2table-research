"""Full HiTab train/dev runner for the existing pilot project. No test access."""
import argparse, json, random, time, tempfile, math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import torch
import pilot_t4 as t
from pilot_t4 import p, hp, ls, e, digest, read, save, require
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import train_preflight as tr

DESC,GEN,CTX,PREFIX=1024,128,4096,12
ROOT=Path('runs/full_hitab')
def enc(tok,text):return tok.encode(text,add_special_tokens=False)

def example(tok,system,x,desc,split):
    # Tokenize description separately. Preserve the chat template and entire question.
    marker='__HITAB_GRID_SLOT_7F08__'
    msgs=[dict(role='system',content=system),dict(role='user',content=marker+'\n\nQuestion: '+x['question'])]
    template=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    left,right=template.split(marker)
    left,right=enc(tok,left),enc(tok,right)
    require(left[0]==tok.bos_token_id,'Expected BOS')
    room=DESC if split=='train' else CTX-GEN-PREFIX-len(left)-len(right)
    require(room>=0,'Full question cannot fit evaluation window: '+str(x['id']))
    inp=left+desc[:room]+right
    y=enc(tok,json.dumps(x['answer'],ensure_ascii=False))
    stop=tok.convert_tokens_to_ids('<|eot_id|>')
    require(stop is not None and stop!=tok.unk_token_id,'Missing EOT')
    target=y[:GEN]+[stop] if split=='train' else []
    return dict(id=str(x['id']),table_id=str(x['table_id']),question=x['question'],gold=x['answer'],
                prompt_ids=inp,answer_ids=target,tokens=len(inp)+PREFIX+len(target),
                description_tokens=len(desc),description_cut=max(0,len(desc)-room),
                gold_tokens=len(y),target_cut=max(0,len(y)-GEN) if split=='train' else 0)

def prepare(a):
    ROOT.mkdir(parents=True,exist_ok=True)
    cfg=read(Path('runs/train_preflight/plan.json'))['cfg']
    cfg={k:cfg[k] for k in ('model','revision','prompt')}
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'],local_files_only=True)
    lookup=tr.lookup(a)
    graphs,vocab,desc,stats,sets,files={}, {}, {}, {}, {}, {}
    def ids(seq):return [vocab.setdefault(x,len(vocab)) for x in seq]
    for split in ['train','dev']:
        src=a.data/f'{split}_samples.jsonl'
        rows=[]
        seen=set()
        tables=Counter()
        for x in tr.raw(src):
            k=str(x['table_id'])
            q=str(x['id'])
            require(q not in seen,'Duplicate ID in '+split+': '+q)
            seen.add(q)
            tables[k]+=1
            if k not in graphs:
                try:
                    obj=lookup(k)
                    g=hp.audit.graph(obj)
                    s,h=hp.labels(obj,g)
                    grid=e.make_table(obj)[0]['grid']
                    desc[k]=enc(tok,grid)
                    graphs[k]=dict(s=ids(s),t=ids(h),I=g['cell_header'],R=g['parent_child'])
                except Exception as exc:
                    raise ValueError(f'{split} table {k}, question {q}: {exc}') from exc
            rows.append(example(tok,cfg['prompt'],x,desc[k],split))
        require(rows and len(rows)==sum(1 for _ in tr.raw(src)),'Coverage mismatch')
        sets[split]=set(tables)
        stats[split]=dict(questions=len(rows),tables=len(tables),multi_question_tables=sum(v>1 for v in tables.values()),
            excluded=0,description_truncated=sum(r['description_cut']>0 for r in rows),
            target_truncated=sum(r['target_cut']>0 for r in rows),gold_over_128=sum(r['gold_tokens']>GEN for r in rows),
            max_gold_tokens=max(r['gold_tokens'] for r in rows),max_input_with_prefix=max(r['tokens']-len(r['answer_ids']) for r in rows),
            max_sequence=max(r['tokens'] for r in rows),source_sha=e.digest(src))
        path=ROOT/f'{split}.jsonl'
        e.atomic_jsonl(path,rows)
        files[path.name]=e.digest(path)
    overlap=sets['train']&sets['dev']
    require(not overlap,'Train/dev table overlap, inspect before training: '+str(sorted(overlap)[:5]))
    index=dict(vocab=list(vocab),graphs=graphs)
    save(ROOT/'index.json',index)
    files['index.json']=e.digest(ROOT/'index.json')
    report=dict(splits=stats,table_overlap=len(overlap),labels=len(vocab),description_train=DESC,
                evaluation_context_including_generation=CTX,generation=GEN,updates_per_epoch=math.ceil(stats['train']['questions']/8))
    plan=dict(cfg=cfg,report=report,files=files,version=e.digest(__file__))
    save(ROOT/'plan.json',plan)
    print(json.dumps(report,indent=2))

@torch.no_grad()
def cache(a,labels,revision):
    # Chunk unusually long RoBERTa inputs at physical capacity instead of dropping suffixes.
    meta=dict(model=hp.MODEL,revision=revision,key=digest(labels),pooling='chunk_mean_v1')
    folder=ROOT/'embeddings'/digest(meta)[:20]
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/'model.json',meta)
    model=None
    blocks=[]
    for start in range(0,len(labels),256):
        path=folder/f'block_{start}.pt'
        strings=labels[start:start+256]
        if path.exists():
            block=torch.load(path,weights_only=True,map_location='cpu')
        else:
            if model is None:
                tok=AutoTokenizer.from_pretrained(hp.MODEL,revision=revision,local_files_only=True)
                model=AutoModel.from_pretrained(hp.MODEL,revision=revision,local_files_only=True).float().to(a.device).eval()
                limit=min(tok.model_max_length,model.config.max_position_embeddings-model.config.pad_token_id-1)-tok.num_special_tokens_to_add(False)
                require(limit>0,'Invalid encoder capacity')
            chunks=[]
            for i,text in enumerate(strings):
                seq=enc(tok,text)
                for j in range(0,max(len(seq),1),limit):
                    chunks.append((i,tok.build_inputs_with_special_tokens(seq[j:j+limit])))
            sums=torch.zeros(len(strings),1024)
            counts=torch.zeros(len(strings),1)
            for j in range(0,len(chunks),32):
                batch=chunks[j:j+32]
                tokens=tok.pad({'input_ids':[s for _,s in batch]},padding=True,return_tensors='pt').to(a.device)
                mask=tokens['attention_mask'].unsqueeze(-1)
                values=(model(**tokens).last_hidden_state*mask).sum(1).cpu()
                sizes=mask.sum(1).cpu()
                for m,(i,_) in enumerate(batch):
                    sums[i]+=values[m]
                    counts[i]+=sizes[m]
            block=torch.nn.functional.normalize(sums/counts,dim=1)
            tmp=path.with_suffix('.tmp')
            torch.save(block,tmp)
            tmp.replace(path)
        require(block.shape==(len(strings),1024) and (block.norm(dim=1)-1).abs().max()<1e-4,'Bad block '+str(path))
        blocks.append(block)
        if start%4096==0:print('Cached',start+len(strings),'/',len(labels),flush=True)
    return folder,torch.cat(blocks)

def route(net,rows,idx,bank,questions):
    # Keep graph keys per table. Select the attention bias per QA record.
    scores={r['uid']:t.relevance(idx['graphs'][r['table_id']],bank,questions[r['question']]) for r in rows}
    bias=t.Bias(net,{'native':scores})
    def set_keys(module,args):
        bias.keys=[x['uid'] for x in args[0]]
        return ([x['table_id'] for x in args[0]],)
    # Bias.select runs first. Replace its keys before graph lookup.
    net.register_forward_pre_hook(set_keys)
    return bias

def prefix(net,rows,arm):
    return net(rows if arm=='t4' else [r['table_id'] for r in rows])[1]

def make_model(base,net):
    torch.manual_seed(42)
    base.config.use_cache=False
    model=p.get_peft_model(base,p.LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,lora_dropout=.05,bias='none',target_modules=['q_proj','v_proj']))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    require(params and all('lora_' in k for k in params),'Unexpected LLM parameters')
    params.update({'branch.'+k:v for k,v in net.named_parameters() if v.requires_grad})
    opt=torch.optim.AdamW(params.values(),lr=1e-5,betas=(.9,.95),weight_decay=.05,foreach=False)
    return model,params,opt

def groups(rows,epoch):
    order=sorted(rows,key=lambda x:x['tokens'])
    # Shuffle length-matched pairs. Keep every partial batch, even at epoch end.
    pairs=[order[i:i+2] for i in range(0,len(order),2)]
    random.Random(42+epoch).shuffle(pairs)
    return [sum(pairs[i:i+4],[]) for i in range(0,len(pairs),4)]

def train(a,model,net,params,opt,rows,sig):
    ck=a.out/'resume.pt'
    progress=dict(epoch=1,next_group=0,nll=0.,tokens=0,steps=0,history=[])
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
        require(sig==state['signature'],'Changed data, settings or code. Use a fresh run directory.')
        with torch.no_grad():
            for k,v in params.items():v.copy_(state['weights'][k])
        opt.load_state_dict(state['opt'])
        progress=state['progress']
        del state
    def checkpoint():
        tmp=ck.with_suffix('.tmp')
        torch.save(dict(signature=sig,weights={k:v.detach() for k,v in params.items()},opt=opt.state_dict(),progress=progress),tmp)
        tmp.replace(ck)
        save(a.out/'progress.json',progress)
    while progress['epoch']<=a.epochs:
        ep=progress['epoch']
        batches=groups(rows,ep)
        model.train()
        net.train()
        for step in range(progress['next_group'],len(batches)):
            torch.manual_seed(4200000+progress['steps'])
            block=batches[step]
            count=sum(len(x['answer_ids']) for x in block)
            opt.zero_grad(set_to_none=True)
            for j in range(0,len(block),a.micro):
                pair=block[j:j+a.micro]
                n=sum(len(x['answer_ids']) for x in pair)
                out=model(**p.inject(model,prefix(net,pair,a.arm),**p.tensors(pair,a.device)),use_cache=False)
                loss=out.loss
                require(torch.isfinite(loss),'Nonfinite loss')
                (loss*(n/count)).backward()
                progress['nll']+=float(loss.detach())*n
                progress['tokens']+=n
                del out,loss
            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            if not progress['steps']:
                for part in ('graph_encoder','qformer','projector','lora_B'):
                    require(any(part in k and v.grad is not None and v.grad.norm()>0 for k,v in params.items()),'Missing gradients '+part)
            opt.step()
            progress['steps']+=1
            progress['next_group']=step+1
            if step%25==0:
                print('epoch',ep,'group',step+1,'/',len(batches),'NLL',round(progress['nll']/progress['tokens'],4),'gradient norm',round(float(norm),2),flush=True)
            if (step+1)%100==0:checkpoint()
        progress['history'].append(dict(epoch=ep,n=len(rows),updates=len(batches),train_nll=progress['nll']/progress['tokens']))
        progress.update(epoch=ep+1,next_group=0,nll=0.,tokens=0)
        checkpoint()
    opt.zero_grad(set_to_none=True)
    return progress

@torch.no_grad()
def evaluate(a,model,net,tok,dev,sig):
    model.eval()
    net.eval()
    stop=tok.convert_tokens_to_ids('<|eot_id|>')
    path=a.out/'dev_predictions.json'
    predictions=[]
    if path.exists():
        previous=read(path)
        require(previous['signature']==sig,'Prediction signature mismatch')
        predictions=previous['rows']
        require([r['id'] for r in predictions]==[r['id'] for r in dev[:len(predictions)]],'Prediction order changed')
    for r in dev[len(predictions):]:
        ids=torch.tensor([r['prompt_ids']],device=a.device)
        kw=p.inject(model,prefix(net,[r],a.arm),ids,torch.ones_like(ids))
        require(kw['inputs_embeds'].shape[1]+GEN<=CTX,'Context overflow')
        result=model.generate(**kw,do_sample=False,temperature=None,top_p=None,top_k=None,max_new_tokens=GEN,
                  pad_token_id=stop,eos_token_id=stop,use_cache=True)[0]
        raw=tok.decode(result,skip_special_tokens=True).strip()
        predictions.append(dict(id=r['id'],table_id=r['table_id'],gold=r['gold'],prediction=raw,
            correct=bool(e.exact_match(raw,r['gold'])),invalid=e.parse_prediction(raw) is None,
            generated_tokens=len(result),ended_eot=int(result[-1])==stop,description_cut=r['description_cut']))
        if len(predictions)%50==0 or len(predictions)==len(dev):
            save(path,dict(signature=sig,rows=predictions))
            print('Dev',len(predictions),'/',len(dev),flush=True)
    require(len(predictions)==len(dev),'Incomplete dev')
    n=len(dev)
    return dict(n=n,correct=sum(r['correct'] for r in predictions),accuracy=sum(r['correct'] for r in predictions)/n,
           invalid=sum(r['invalid'] for r in predictions),missing_eot=sum(not r['ended_eot'] for r in predictions),
           metric='pilot normalized unordered JSON exact match',split='dev')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--repo',type=Path,default=Path('../h2table'))
    parser.add_argument('--data',type=Path,default=Path.home()/'datasets/HiTab/data')
    parser.add_argument('--arm',choices=['t2','t4'],default='t2')
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--micro',type=int,choices=[1,2],default=2)
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    require(a.epochs>0,'Choose a positive epoch count')
    if a.action=='prepare':return prepare(a)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 GPU required')
    a.device='cuda'
    a.out=a.out or ROOT/a.arm
    a.out.mkdir(parents=True,exist_ok=True)
    plan=read(ROOT/'plan.json')
    require(plan['version']==e.digest(__file__),'Rerun prepare after code changes')
    for name,sha in plan['files'].items():require(e.digest(ROOT/name)==sha,'Changed '+name)
    train_rows=list(tr.raw(ROOT/'train.jsonl'))
    dev=list(tr.raw(ROOT/'dev.jsonl'))
    for split,rows in [('train',train_rows),('dev',dev)]:
        require(e.digest(a.data/f'{split}_samples.jsonl')==plan['report']['splits'][split]['source_sha'],'Source changed')
        for r in rows:r['uid']=split+'/'+r['id']
    cfg=plan['cfg']
    idx=read(ROOT/'index.json')
    revision=read(p.PILOT/'model.json')['revision']
    folder,bank=cache(a,idx['vocab'],revision)
    questions={}
    if a.arm=='t4':
        labels=list(dict.fromkeys(r['question'] for r in train_rows+dev))
        _,vectors=cache(a,labels,revision)
        questions=dict(zip(labels,vectors))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp:
        a.cache=Path(tmp)/'graphs'
        a.cache.mkdir()
        for f in folder.glob('block_*.pt'):(a.cache/f.name).symlink_to(f.resolve())
        old=read(p.PILOT/'smoke.json')
        save(a.cache/'smoke.json',old)
        save(a.cache/'index.json',idx)
        save(a.cache/'model.json',dict(key=digest(idx)))
        net,sha,_=ls.branch(a,tmp,4096)
        require(sha==read(p.PILOT/'qformer_smoke.json')['source_sha256'],'Source changed')
        if a.arm=='t4':route(net,train_rows+dev,idx,bank,questions)
        sig=digest([plan,a.arm,a.epochs,sha,revision,old['config'],old['source_hashes'],
                    [e.digest(m.__file__) for m in (hp,ls,p,t,e,tr)]])
        base=AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],torch_dtype=torch.bfloat16,
              attn_implementation='sdpa',device_map={'':0},local_files_only=True)
        model,params,opt=make_model(base,net)
        progress=train(a,model,net,params,opt,train_rows,sig)
        metrics=evaluate(a,model,net,AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'],local_files_only=True),dev,sig)
        metrics.update(arm=a.arm,signature=sig,training=progress['history'],peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        save(a.out/'metrics.json',metrics)
        print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
