"""Compare dev predictions using paired table-cluster resampling."""
import argparse,json,random
from pathlib import Path
from collections import defaultdict

def compare(a,b,n=5000):
    if len(a)!=len(b) or not a: raise ValueError('Different coverage or empty dev')
    groups=defaultdict(list)
    wins=losses=0
    seen=set()
    for x,y in zip(a,b):
        if x['id'] in seen or any(x[k]!=y[k] for k in ('id','table_id','gold')):
            raise ValueError('Duplicate or mismatched example')
        seen.add(x['id'])
        delta=int(y['correct'])-int(x['correct'])
        groups[x['table_id']].append(delta)
        wins+=delta>0
        losses+=delta<0
    pairs=[(sum(v),len(v)) for v in groups.values()]
    rng=random.Random(42)
    boot=[]
    for _ in range(n):
        s,c=zip(*rng.choices(pairs,k=len(pairs)))
        boot.append(100*sum(s)/sum(c))
    boot.sort()
    return dict(questions=len(a),tables=len(groups),wins=wins,losses=losses,
        t4_minus_t2_pp=100*(wins-losses)/len(a),paired_table_bootstrap_95ci_pp=[boot[int(n*.025)],boot[int(n*.975)]],
        bootstrap=n,seed=42)

if __name__=='__main__':
    root=Path('runs/full_hitab')
    read=lambda path:json.loads(path.read_text())
    def arm(name):
        run=root/name
        obj=read(run/'dev_predictions.json')
        m=read(run/'metrics.json')
        if m['arm']!=name or m['signature']!=obj['signature'] or len(obj['rows'])!=read(root/'plan.json')['report']['splits']['dev']['questions']:
            raise ValueError('Incomplete or mismatched run')
        return obj['rows']
    report=compare(arm('t2'),arm('t4'))
    text=json.dumps(report,indent=2)
    (root/'comparison.json').write_text(text)
    print(text)
