"""Private-reference scoring, with one exchange per permutation cycle."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from exchanges import exchanges

def signature(x):return tuple(tuple(map(int,r))for r in x)
def interval_error(t,lo,hi):return max(lo-t,0.,t-hi)

def predicted_events(pred,defenders,times,blocks):
    events=[]
    for i in range(1,len(pred)):
        if blocks[i]!=blocks[i-1]:continue
        for s in exchanges(defenders,pred[i-1],pred[i]):events.append({'signature':s,'time':float((times[i-1]+times[i])/2)})
    return events

def match_events(truth,predicted):
    """Match same exchange signatures one-to-one; timing is a separate diagnostic, no cutoff."""
    groups=defaultdict(lambda:[[],[]])
    for e in truth:groups[signature(e['signature'])][0].append(e)
    for e in predicted:groups[signature(e['signature'])][1].append(e)
    matched=[]
    for ts,ps in groups.values():
        if not ts or not ps:continue
        cost=np.array([[interval_error(p['time'],t['lo'],t['hi'])for p in ps]for t in ts]);ri,ci=linear_sum_assignment(cost)
        matched.extend(float(cost[i,j])for i,j in zip(ri,ci))
    return len(matched),len(predicted)-len(matched),len(truth)-len(matched),matched

def summary(rows):
    tp=sum(r['tp']for r in rows);fp=sum(r['fp']for r in rows);fn=sum(r['fn']for r in rows);err=[e for r in rows for e in r['timing_errors']]
    return {'pairing_accuracy':float(np.mean([r['pairing_accuracy']for r in rows])),
            'switch_f1':2*tp/(2*tp+fp+fn)if 2*tp+fp+fn else 1.,
            'switch_precision':tp/(tp+fp)if tp+fp else (1. if not fn else 0.),
            'switch_recall':tp/(tp+fn)if tp+fn else 1.,
            'switch_timing_mae_seconds':float(np.mean(err))if err else None,
            'matched_switches':tp,'false_switches':fp,'missed_switches':fn,'possessions':len(rows)}

def run(reference_dir,prediction_dir,output_dir):
    ref,preds,out=map(Path,(reference_dir,prediction_dir,output_dir));out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ref/'manifest.json').read_text());meta=json.loads((ref/'reference.json').read_text());rows=[]
    for pid in manifest['possessions']:
        with np.load(ref/(pid+'.npz'),allow_pickle=False)as d:y,defenders,times,blocks=d['assignment'],d['defender_ids'],d['time'],d['block_id']
        p=np.load(preds/(pid+'.npy'),allow_pickle=False)
        allowed=np.unique(y[y>=0])
        if p.shape!=y.shape or not np.isin(p,allowed).all()or any(len(set(r))!=5 for r in p):raise ValueError('Invalid pairing predictions: '+pid)
        valid=(y>=0).all(axis=1);accuracy=float((p[valid]==y[valid]).mean())
        pe=predicted_events(p,defenders,times,blocks);truth=meta[pid]['switches']
        # A correctly identified exchange anywhere inside its transition gap is a true positive.
        # Wrong exchanges in a gap still count as false alarms.
        tp,fp,fn,errors=match_events(truth,pe)
        rows.append({'possession_id':pid,'difficulty':meta[pid]['difficulty'],'pairing_accuracy':accuracy,'tp':tp,'fp':fp,'fn':fn,'timing_errors':errors,'predicted_switches':pe})
    result=summary(rows)
    # No matched switches: omit timing rather than claim zero error.
    scores={k:v for k,v in result.items()if v is not None}
    for difficulty in [1,2,3]:
        selected=[r for r in rows if r['difficulty']==difficulty]
        if selected:
            for k,v in summary(selected).items():
                if v is not None:scores[f'tier{difficulty}_{k}']=v
    scores['runtime_seconds']=json.loads((preds/'metadata.json').read_text())['runtime_seconds']
    (out/'scores.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
    (out/'details.json').write_text(json.dumps({'annotation_status':'preliminary_second_review_pending','summary':result,'possessions':rows},indent=2,allow_nan=False))
    print(json.dumps(scores,indent=2));return scores
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference-dir',default='/app/input/ref');p.add_argument('--prediction-dir',default='/app/input/res');p.add_argument('--output-dir',default='/app/output');a=p.parse_args();run(a.reference_dir,a.prediction_dir,a.output_dir)
