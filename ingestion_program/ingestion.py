import argparse,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
KEYS={'game_clock','time','block_id','defense_xy','offense_xy','ball_xyz','shot_clock','defender_ids','offensive_ids'}
def run(input_dir,output_dir,submission_dir):
    inp,out,sub=map(Path,(input_dir,output_dir,submission_dir));out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((inp/'manifest.json').read_text());start=time.perf_counter();sys.path.insert(0,str(sub.resolve()))
    spec=importlib.util.spec_from_file_location('submitted_nba_model',sub/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);model=module.Model(str(sub.resolve()))
    for pid in manifest['possessions']:
        with np.load(inp/(pid+'.npz'),allow_pickle=False)as d:
            if set(d.files)!=KEYS:raise ValueError('Unexpected input fields')
            tracking={k:d[k]for k in KEYS}
        pred=np.asarray(model.predict(tracking));n=len(tracking['time']);allowed=tracking['offensive_ids']
        if pred.shape!=(n,5)or not np.isin(pred,allowed).all():raise ValueError('Return (frames,5) offensive player IDs, one column per defender')
        if any(len(set(row))!=5 for row in pred):raise ValueError('Each frame must be a one-to-one pairing of all five players')
        np.save(out/(pid+'.npy'),pred.astype(np.int64));print(pid,':',n,'frames completed',flush=True)
    (out/'metadata.json').write_text(json.dumps({'runtime_seconds':time.perf_counter()-start}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-dir',default='/app/input_data');p.add_argument('--output-dir',default='/app/output');p.add_argument('--submission-dir',default='/app/ingested_program');a=p.parse_args();run(a.input_dir,a.output_dir,a.submission_dir)
