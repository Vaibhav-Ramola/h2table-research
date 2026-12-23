"""CPU-only topology audit of raw HiTab tables and optional pilot selection diagnostic.
Reference: lila120/h2table hitab_complex_hyper.py blob 2067338af25784ab44dd4abffc0cefab962d07a2.
No embedding model, training, or changes to the source files.
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def graph(t):
    rows=t["texts"]
    h=t.get("top_header_rows_num",0)
    w=t.get("left_header_columns_num",0)
    if not rows or not 0<=h<len(rows) or not 0<=w<len(rows[0]):
        raise ValueError("Invalid header boundaries")
    # Filling valid merges changes values only. Detect failures before indexing.
    for m in t.get("merged_regions",[]):
        a,b,c,d=(m[k] for k in ("first_row","last_row","first_column","last_column"))
        if not (0<=a<=b<len(rows) and 0<=c<=d and c<len(rows[a])):
            raise ValueError(f"Bad anchor or row bounds: {m}")
        if any(len(rows[i])<min(len(rows[0]),d+1) for i in range(a,b+1)):
            raise ValueError(f"Ragged merge: {m}")
    headers=[{"axis":"root"}]
    tree=[]
    assignments={"row":{},"column":{}}
    collisions=[]
    def visit(node,parent,axis):
        i=len(headers)
        r,c=node.get("row_index",-1),node.get("column_index",-1)
        children=node.get("children") or []
        headers.append(dict(axis=axis,r=r,c=c,leaf=not children))
        tree.append([parent,i])
        pos,cut=(r,h) if axis=="row" else (c,w)
        if min(r,c)>=0 and pos>=cut:
            mapping=assignments[axis]
            if pos in mapping:
                collisions.append([axis,pos,mapping[pos],i])
            mapping[pos]=i
        for child in children:
            visit(child,i,axis)
    for key,axis in (("top_root","column"),("left_root","row")):
        for child in (t.get(key) or {}).get("children") or []:
            visit(child,0,axis)
    cells=[]
    links=[]
    counts=Counter(tables=1,headers=len(headers),tree_edges=len(tree),overwrites=len(collisions),
                   cells=0,incidences=0,missing_row=0,missing_column=0,isolated=0,
                   both_links=0,both_leaf_links=0,internal_links=0)
    for r in range(h,len(rows)):
        for c in range(w,len(rows[r])):
            i=len(cells)
            cells.append([r,c])
            targets=[]
            for axis,pos in (("column",c),("row",r)):
                target=assignments[axis].get(pos)
                if target is None:
                    counts["missing_"+axis]+=1
                else:
                    links.append([i,target])
                    targets.append(target)
            internal=sum(not headers[j]["leaf"] for j in targets)
            counts["internal_links"]+=internal
            counts["isolated"]+=not targets
            counts["both_links"]+=len(targets)==2
            counts["both_leaf_links"]+=len(targets)==2 and internal==0
    counts.update(cells=len(cells),incidences=len(links))
    if not cells:
        raise ValueError("No body cells")
    return dict(counts=dict(counts),headers=headers,cells=cells,overwrites=collisions,
                parent_child=tree,cell_header=links)


def selection(root,gold):
    import experiment as e
    raw={}
    for line in (root/"pilot100_selection_preds.jsonl").read_text().splitlines():
        v=json.loads(line)
        q,m=v["id"],v["mode"]
        if q not in gold or (q,m) in raw or v["table_id"]!=gold[q]["table_id"] or m not in ("selected","random"):
            raise ValueError("Mismatched prediction")
        raw[q,m]=v
    audit=json.loads((root/"pilot100_selection_audit.json").read_text())
    pairs=Counter()
    cases=[]
    totals=Counter()
    for q,row in gold.items():
        status=[]
        for m in ("selected","random"):
            rec=raw[q,m]
            s=rec["prediction"]
            outcome="invalid" if e.parse_prediction(s) is None else ("correct" if e.exact_match(s,row["answer"]) else "wrong")
            status.append(outcome)
            if outcome=="invalid":
                cases.append(dict(id=q,mode=m,question=row["question"],raw=s,
                                  generated_tokens=rec.get("generated_tokens")))
        pairs[" / ".join(status)]+=1
        if audit[q]["different"]:
            totals["distinct"]+=1
            for m,x in zip(("selected","random"),status):
                totals[m+"_correct"]+=x=="correct"
    return dict(selected_then_random=dict(pairs),distinct_subset=dict(totals),invalid_outputs=cases)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=Path.home()/"datasets/HiTab/data/tables")
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--selection",action="store_true",help="Also use local experiment.py to audit saved answers")
    a=p.parse_args()
    data=[json.loads(x) for x in (a.runs/"pilot100.jsonl").read_text().splitlines() if x.strip()]
    gold={v["id"]:v for v in data}
    if not gold or len(gold)!=len(data): raise ValueError("Empty or duplicate manifest IDs")
    ids={str(v["table_id"]) for v in data}
    files={k:[] for k in ids}
    for f in a.tables.rglob("*.json"):
        if f.stem in files: files[f.stem].append(f)
    totals=Counter()
    errors={}
    graphs={}
    for k in sorted(ids):
        try:
            candidates=[json.loads(f.read_text()) for f in files[k]]
            valid=[t for t in candidates if isinstance(t,dict) and "texts" in t]
            if len(valid)!=1: raise ValueError(f"Found {len(valid)} matching tables under {a.tables}")
            g=graph(valid[0])
            graphs[k]=g
            totals.update(g["counts"])
        except (KeyError,ValueError,IndexError,TypeError) as ex:
            errors[k]=str(ex)
    summary=dict(questions=len(gold),expected_tables=len(ids),totals=dict(totals),failed_tables=len(errors))
    out=dict(summary=summary,errors=errors,graphs=graphs)
    target=a.runs/"pilot100_topology.json"
    target.write_text(json.dumps(out,ensure_ascii=False))
    print(json.dumps(summary,indent=2))
    if errors: print("Inspect errors in",target)
    if a.selection:
        result=selection(a.runs,gold)
        (a.runs/"pilot100_parse_audit.json").write_text(json.dumps(result,indent=2))
        print(json.dumps({k:v for k,v in result.items() if k!="invalid_outputs"},indent=2))
    if errors: raise SystemExit(1)


if __name__=="__main__": main()
