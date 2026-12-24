"""Paired full HiTab dev audit. Standard library only. Reads saved files only."""
import argparse, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read(path): return json.loads(path.read_text(encoding='utf-8'))

def height(g):
    # Count recorded edges from synthetic root to deepest node.
    depth={0:0}
    for parent,child in g['R']:
        require(parent in depth and child not in depth,'Invalid header tree order')
        depth[child]=depth[parent]+1
    require(len(depth)==len(g['t']),'Incomplete header tree')
    return max(depth.values())

def paired(rows):
    groups=defaultdict(list)
    for r in rows: groups[r['table_id']].append(r['delta'])
    a=[(sum(v),len(v)) for v in groups.values()]
    wins=sum(r['delta']==1 for r in rows)
    losses=sum(r['delta']==-1 for r in rows)
    net=wins-losses
    return dict(n=len(rows),tables=len(a),wins=wins,losses=losses,net=net,
                t2_pct=round(100*mean(r['t2_correct'] for r in rows),3),
                t4_pct=round(100*mean(r['t4_correct'] for r in rows),3),
                delta_pp=round(100*net/len(rows),4)),a

def robustness(a):
    # Conditional on nonzero table totals, swap both systems' labels within
    # entire tables under the sharp null of exchangeability of the two arms.
    dist=Counter({0:1})
    for d,n in a:
        if not d:continue
        nxt=Counter()
        for s,num in dist.items():
            nxt[s+d]+=num
            nxt[s-d]+=num
        dist=nxt
    net=sum(d for d,n in a)
    n=sum(k for d,k in a)
    p=sum(v for s,v in dist.items() if abs(s)>=abs(net))/sum(dist.values())
    rng=random.Random(42)
    boot=[]
    for _ in range(5000):
        sample=rng.choices(a,k=len(a))
        boot.append(100*mean(d/k for d,k in sample))
    boot.sort()
    loo=[100*(net-d)/(n-k) for d,k in a if k<n]
    return dict(tables_favor_t4=sum(d>0 for d,k in a),tables_favor_t2=sum(d<0 for d,k in a),
                tied_tables=sum(d==0 for d,k in a),cluster_sign_flip_p=p,
                equal_table_weight_delta_pp=100*mean(d/k for d,k in a),
                equal_table_weight_bootstrap_ci95_pp=[boot[125],boot[4875]],
                leave_one_table_out_question_delta_range_pp=[min(loo),max(loo)] if loo else None)

def audit(root):
    plan=read(root/'plan.json')
    for name in ('index.json','dev.jsonl'):
        require(hashlib.sha256((root/name).read_bytes()).hexdigest()==plan['files'][name],name+' hash mismatch')
    dev=[json.loads(s) for s in (root/'dev.jsonl').read_text().splitlines() if s.strip()]
    graphs=read(root/'index.json')['graphs']
    size=Counter(x['table_id'] for x in dev)
    require(len(set(x['id'] for x in dev))==len(dev)==plan['report']['splits']['dev']['questions'],'Dev coverage mismatch')
    arms=[]
    for name in ('t2','t4'):
        m=read(root/name/'metrics.json')
        obj=read(root/name/'dev_predictions.json')
        pred=obj['rows']
        require(m['arm']==name and m['split']=='dev' and m['signature']==obj['signature'],'Run mismatch')
        require(m['n']==len(pred)==len(dev) and sum(x['correct'] for x in pred)==m['correct'] and
                sum(x['invalid'] for x in pred)==m['invalid'],'Metrics mismatch')
        arms.append(pred)
    rows=[]
    for r,x,y in zip(dev,*arms):
        require(all(r[k]==x[k]==y[k] for k in ('id','table_id','gold')),'Paired ID mismatch')
        k=r['table_id']
        rows.append(dict(id=r['id'],table_id=k,question=r['question'],gold=r['gold'],
                         graph_depth=height(graphs[k]),questions_on_table=size[k],
                         description_tokens=r['description_tokens'],
                         length_group='above_1024' if r['description_tokens']>1024 else 'up_to_1024',
                         multiplicity='multiple' if size[k]>1 else 'single',
                         parsing='both_valid' if not (x['invalid'] or y['invalid']) else 'any_invalid',
                         t2=x['prediction'],t4=y['prediction'],t2_correct=x['correct'],t4_correct=y['correct'],
                         t2_invalid=x['invalid'],t4_invalid=y['invalid'],delta=int(y['correct'])-int(x['correct'])))
    overall,clusters=paired(rows)
    report=dict(overall=overall,robustness=robustness(clusters),
                raw_changed=sum(r['t2']!=r['t4'] for r in rows),
                changed_correctness=sum(bool(r['delta']) for r in rows))
    for field in ['multiplicity','graph_depth','length_group','parsing']:
        report[field]={str(v):paired([r for r in rows if r[field]==v])[0] for v in sorted({r[field] for r in rows})}
    out=root/'audit'
    out.mkdir(exist_ok=True)
    for name,data in [('report',report),('disagreements',[r for r in rows if r['delta']])]:
        (out/(name+'.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False))
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('runs/full_hitab'))
    print(json.dumps(audit(ap.parse_args().root),indent=2))
