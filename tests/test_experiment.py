import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import experiment as e

def node(r,c,*children):
    return {"row_index":r,"column_index":c,"children":list(children)}

TABLE={
    "title":"Pump specifications",
    "texts":[["Model","Pressure","","Temperature",""],
             ["","Min","Max","Min","Max"],
             ["Pump A","2","10","0","80"],
             ["Pump B","3","15","-10","100"]],
    "merged_regions":[{"first_row":0,"last_row":0,"first_column":1,"last_column":2},
                      {"first_row":0,"last_row":0,"first_column":3,"last_column":4},
                      {"first_row":0,"last_row":1,"first_column":0,"last_column":0}],
    "top_header_rows_num":2,"left_header_columns_num":1,
    "top_root":node(-1,-1,node(0,1,node(1,1),node(1,2)),node(0,3,node(1,3),node(1,4))),
    "left_root":node(-1,-1,node(2,0),node(3,0))
}

class Tests(unittest.TestCase):
    def test_paths_and_depth(self):
        texts,d,q=e.make_table(TABLE)
        self.assertEqual(d,2)
        self.assertEqual(q["annotated_paths"],6)
        self.assertEqual(q["exact_paths"],6)
        self.assertIn('"2":[[0,1,"Pressure"],[1,2,"Max"]]',texts["oracle"])
        self.assertTrue(texts["oracle"].startswith(texts["grid"]))
        self.assertTrue(texts["heuristic"].startswith(texts["grid"]))

    def test_hierarchy_parent_row(self):
        t={**TABLE,"left_root":node(-1,-1,node(2,0,node(3,0)))}
        matrix,anchors=e.table_grid(t)
        gold=e.header_paths(t,matrix,anchors,"oracle")
        heuristic=e.header_paths(t,matrix,anchors,"heuristic")
        self.assertEqual(gold["rows"][2],[(2,0)])
        self.assertEqual(gold["rows"][3],[(2,0),(3,0)])
        self.assertNotEqual(gold["rows"][3],heuristic["rows"][3])

    def test_metric(self):
        self.assertTrue(e.exact_match('["1,200", "Pump A"]',[1200.0,"pump a"]))
        self.assertFalse(e.exact_match('["15%"]',[15]))
        self.assertFalse(e.exact_match('["a","a"]',["a"]))
        self.assertFalse(e.exact_match('not json',[15]))
        self.assertTrue(e.exact_match('```json\n[15]\n```',[15]))

    def test_cpu_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"tables").mkdir()
            (root/"tables"/"1.json").write_text(json.dumps(TABLE))
            (root/"dev_samples.jsonl").write_text(json.dumps({"id":"q1","table_id":"1","question":"Max pressure of Pump B?","answer":[15]})+"\n")
            manifest=root/"manifest.jsonl"; predictions=root/"predictions.jsonl"; metrics=root/"metrics.json"
            script=str(Path(e.__file__))
            subprocess.run([sys.executable,script,"prepare","--data",str(root),"--output",str(manifest)],check=True,capture_output=True)
            records=list(e.read_jsonl(manifest))
            self.assertEqual(len(records),1)
            e.atomic_jsonl(predictions,[{"id":"q1","mode":m,"prediction":"[15]" if m!="grid" else "[10]","input_tokens":30} for m in e.MODES])
            subprocess.run([sys.executable,script,"evaluate","--manifest",str(manifest),"--predictions",str(predictions),"--output",str(metrics),"--bootstrap","10"],check=True,capture_output=True)
            report=json.loads(metrics.read_text())
            self.assertEqual(report["paired"],1)
            self.assertEqual(report["contrasts"]["oracle_minus_grid"]["pp"],100)

if __name__=="__main__":
    unittest.main()
