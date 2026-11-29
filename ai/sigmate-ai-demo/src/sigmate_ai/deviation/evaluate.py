"""Frozen-model external validation. Never selects a model or tunes thresholds."""
import collections,json
from pathlib import Path
import numpy as np
from .train import Safe
from .model import DeviationPredictor
from sigmate_ai.coach.reference import save_json
ROOT=Path('/workspace/training');REPO=ROOT/'Sigmate'
MAPPING=[0,16,15,18,17,5,2,6,3,7,4,12,9,13,10,14,11]
# Coarse instruction-to-region proxies, NOT manual per-joint ground truth.
REGIONS={2:{15,16},3:{13,14},4:{11,12,13,14},5:{5,6,11,12}}
LABELS={1:'correct',2:'feet_too_wide',3:'knees_inward',4:'not_low_enough',5:'front_bent',10:'unmapped_instruction'}
def main():
 model=DeviationPredictor(REPO/'ai/sigmate-ai-demo/artifacts/deviation/normal-bundle.json')
 with (ROOT/'data/ec3d/data_3D.pickle').open('rb') as f:d=Safe(f).load()
 labels=d['labels'];poses=d['poses'];groups=collections.defaultdict(list)
 for i,row in enumerate(labels):
  if row[0]=='SQUAT':groups[tuple(row[:4])].append(i)
 records=[]
 for (act,subject,lab,rep),ix in groups.items():
  order=np.argsort(labels[ix,4].astype(int));ix=np.array(ix)[order];q=poses[ix].transpose(0,2,1)[:,MAPPING]
  # Source triangulation coordinate frame: determine gravity axis/sign using head vs ankles,
  # independently per clip from geometry (no instruction labels), then front projection.
  up=np.nanmedian(q[:,0]-(q[:,15]+q[:,16])/2,axis=0);vertical=int(np.argmax(np.abs(up)))
  horiz=0 if vertical!=0 else 1
  p=np.stack([q[:,:,horiz],-np.sign(up[vertical])*q[:,:,vertical]],axis=-1)
  pred=model.predict(p,'squat');label=int(lab)
  records.append(dict(subject=subject,label=label,instruction=LABELS.get(label,'unmapped'),rep=rep,vertical_axis=vertical,
   available=pred['available'],deviation_score=pred.get('deviation_score'),ranking=pred.get('joint_ranking',[])))
 metrics=[]
 for subject in sorted(set(r['subject'] for r in records)):
  rows=[r for r in records if r['subject']==subject and r['available'] and r['label'] in REGIONS]
  metrics.append(dict(subject=subject,n=len(rows),top1_region_proxy=float(np.mean([bool(set(r['ranking'][:1])&REGIONS[r['label']]) for r in rows])) if rows else None,
   top2_region_proxy=float(np.mean([bool(set(r['ranking'][:2])&REGIONS[r['label']]) for r in rows])) if rows else None))
 rows=[r for r in records if r['available'] and r['label'] in REGIONS]
 total=dict(n=len(rows),top1_region_proxy=float(np.mean([bool(set(r['ranking'][:1])&REGIONS[r['label']]) for r in rows])),
  top2_region_proxy=float(np.mean([bool(set(r['ranking'][:2])&REGIONS[r['label']]) for r in rows])))
 save_json(REPO/'docs/training/deviation-ec3d.json',dict(policy='All EC3D participants are external held-out evaluation; no fitting/calibration. Coarse instruction-to-region proxy only, not joint-labelled accuracy.',mapping={k:sorted(v) for k,v in REGIONS.items()},subjects=metrics,total=total,
  excluded_unmapped=sum(r['label'] not in [1,2,3,4,5] for r in records),records=records))
 from sigmate_ai.coach.train import load_sets,count_set
 sets,_=load_sets(ROOT/'data/mmfit')
 config={'adaptive':True,'min_range':12,'fraction':.35,'confirm':2}
 counting=[]
 for s in sets:
  if s['split']=='test':
   n=count_set(s['pose'],s['exercise'],config)
   counting.append(dict(exercise=s['exercise'],expected=s['expected'],count=n,absolute_error=abs(n-s['expected'])))
 save_json(REPO/'docs/training/deviation-counting.json',dict(config=config,sets=len(counting),mae=float(np.mean([r['absolute_error'] for r in counting])),results=counting))
 print(json.dumps(dict(ec3d=total,count_sets=len(counting))),flush=True)
if __name__=='__main__':main()
