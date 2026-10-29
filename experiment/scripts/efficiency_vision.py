"""Isolated native-method measurements for the paper's accuracy/compute table."""
import argparse,json,subprocess,sys
from pathlib import Path
from execution_scope import excluded_methods,method_enabled
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);args=p.parse_args()
cfg=json.loads((R/'configs/vision_v1.json').read_text());rows=[]
folder=R/'diagnostics'/('efficiency_'+args.dataset);folder.mkdir(parents=True,exist_ok=True)
for method in cfg['methods']+['attribution']:
 if not method_enabled(method):continue
 out=folder/(method+'.json')
 if not out.exists():
  with (folder/(method+'.log')).open('w') as log:
   subprocess.run([sys.executable,'scripts/profile_vision.py','--worker','--method',method,'--dataset',args.dataset,'--out',str(out)],cwd=R,stdout=log,stderr=log,check=True)
 row=json.loads(out.read_text());row['milliseconds_per_sample']=1000/row['samples_per_second'];rows.append(row)
(R/'manifests'/('efficiency_'+args.dataset+'.json')).write_text(json.dumps(dict(dataset=args.dataset,rows=rows,note='Each method isolated on GPU0, native outputs; repeated clean source batch. Loader and added output-EM cost excluded.'),indent=2))
