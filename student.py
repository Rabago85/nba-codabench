"""Run, evaluate on your own annotations, or package a model. No private data."""
import argparse,csv,json,subprocess,sys,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'scoring_program'))
from exchanges import exchanges

def references(data,labels,dest):
    dest.mkdir(parents=True,exist_ok=True);manifest=json.loads((data/'manifest.json').read_text());rows=defaultdict(list)
    with labels.open(newline='',encoding='utf-8-sig')as f:
        for row in csv.DictReader(f):rows[row['possession_id']].append(row)
    meta={}
    for pid in manifest['possessions']:
        if pid not in rows:raise ValueError('Missing your annotations for '+pid)
        with np.load(data/(pid+'.npz'),allow_pickle=False)as d:gc,ts,blocks,defenders,off=d['game_clock'],d['time'],d['block_id'],d['defender_ids'],d['offensive_ids']
        byseg=defaultdict(list)
        for row in rows[pid]:byseg[row['possession_segment_id']].append(row)
        segs=[]
        for sid,group in byseg.items():
            if len(group)!=5:raise ValueError('Each segment needs five rows: '+sid)
            try:mapping={int(r['defender_id']):int(r['guarded_offensive_player_id'])for r in group}
            except ValueError:raise ValueError('Fill every guarded_offensive_player_id in your label CSV')
            if set(mapping)!=set(defenders)or set(mapping.values())!=set(off):raise ValueError('Use each actual defender and offensive player exactly once')
            starts={float(r['segment_start_game_clock_s'])for r in group};ends={float(r['segment_end_game_clock_s'])for r in group}
            if len(starts)!=1 or len(ends)!=1:raise ValueError('All five rows must share segment times')
            start=starts.pop();end=ends.pop()
            if start<end:raise ValueError('Game clock counts down; start must be >= end')
            segs.append(dict(start=start,end=end,mapping=mapping))
        segs.sort(key=lambda x:-x['start']);y=np.full((len(ts),5),-1,dtype=np.int64)
        for s in segs:y[(gc<=s['start'])&(gc>=s['end'])]=[s['mapping'][int(d)]for d in defenders]
        if not(y>=0).all(axis=1).any():raise ValueError('No labeled frames for '+pid)
        switches=[];origin=float(gc[0]+ts[0])
        for a,b in zip(segs,segs[1:]):
            if a['end']<b['start']:raise ValueError('Segments overlap')
            old=(gc<=a['start'])&(gc>=a['end']);new=(gc<=b['start'])&(gc>=b['end'])
            if not(set(blocks[old])&set(blocks[new])):continue
            for signature in exchanges(defenders,[a['mapping'][int(d)]for d in defenders],[b['mapping'][int(d)]for d in defenders]):switches.append(dict(signature=signature,lo=origin-a['end'],hi=origin-b['start']))
        np.savez_compressed(dest/(pid+'.npz'),assignment=y,time=ts,game_clock=gc,block_id=blocks,defender_ids=defenders)
        meta[pid]={'difficulty':int(rows[pid][0].get('difficulty')or 0),'switches':switches}
    (dest/'manifest.json').write_text(json.dumps(manifest));(dest/'reference.json').write_text(json.dumps(meta))

if __name__=='__main__':
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='command',required=True)
    for name in ['predict','evaluate']:
        a=sp.add_parser(name);a.add_argument('--data',required=True);a.add_argument('--submission',default=str(R/'submission'));a.add_argument('--out',default='local_results')
        if name=='evaluate':a.add_argument('--labels',required=True)
    a=sp.add_parser('package');a.add_argument('--submission',default=str(R/'submission'));a.add_argument('--out',default='submission.zip');a=p.parse_args()
    sub=Path(a.submission).resolve();out=Path(a.out).resolve()
    if a.command=='package':
        if not(sub/'model.py').is_file():raise FileNotFoundError('model.py must be at the submission root')
        if out.is_relative_to(sub):raise ValueError('Save the ZIP outside the submission folder')
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED)as z:
            for f in sub.rglob('*'):
                if f.is_file()and '__pycache__'not in f.parts:z.write(f,f.relative_to(sub))
        print('Upload',out)
    else:
        data=Path(a.data).resolve();manifest=json.loads((data/'manifest.json').read_text())
        if any(pid.startswith('0021500468')for pid in manifest['possessions']):raise ValueError('Private evaluation game is not permitted for student development')
        subprocess.run([sys.executable,str(R/'ingestion_program/ingestion.py'),'--input-dir',str(data),'--output-dir',str(out/'predictions'),'--submission-dir',str(sub)],check=True)
        if a.command=='evaluate':
            references(data,Path(a.labels).resolve(),out/'reference')
            subprocess.run([sys.executable,str(R/'scoring_program/scoring.py'),'--reference-dir',str(out/'reference'),'--prediction-dir',str(out/'predictions'),'--output-dir',str(out/'scores')],check=True)
