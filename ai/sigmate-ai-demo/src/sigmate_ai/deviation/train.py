"""Reproducible participant-held-out good-only fit; bad labels never enter fitting."""
import argparse,csv,json,pickle,re,collections,time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from .model import prepare,fit,DeviationPredictor,view_of
from sigmate_ai.coach.geometry import JOINTS,resample,features
from sigmate_ai.coach.reference import save_json
ROOT=Path('/workspace/training');REPO=ROOT/'Sigmate'
class Safe(pickle.Unpickler):
 def find_class(self,module,name):
  allowed={('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','_reconstruct'),('numpy','ndarray'),('numpy','dtype'),('numpy.core.multiarray','scalar'),('numpy._core.multiarray','scalar')}
  if (module,name) not in allowed:raise ValueError('unsupported pickle global')
  return super().find_class(module,name)
def collect():
 out=[];excluded=[]
 split=json.loads((REPO/'docs/training/mendeley-split.json').read_text())['subjects']
 for row in json.loads((ROOT/'data/mendeley/repetitions.json').read_text()):
  file=ROOT/'data/mendeley/reps'/row['file']
  try:
   with np.load(file,allow_pickle=False) as d:p=np.asarray(d['pose'])
   prepare(p)
   part=next(k for k,v in split.items() if int(row['subject']) in v)
   out.append(dict(dataset='mendeley',subject='m'+str(row['subject']),split=part,profile=row['exercise'],exercise=row['exercise'],view=row['view'],bad=int(row['label']),pose=p,id=row['file']))
  except ValueError as e:excluded.append(dict(dataset='mendeley',id=row['file'],reason=str(e)))
 root=ROOT/'data/rehab'
 rows=[r for r in csv.DictReader((root/'Segmentation.csv').open(),delimiter=';') if r['exercise_id'] in ['3','6']]
 for file in sorted((root/'poses').glob('*.npz')):
  video=file.stem.split('-')[0];cam=17 if 'Camera17' in file.stem else 18
  with np.load(file,allow_pickle=False) as d:p=d['poses'];conf=d['confidence'];frames=d['frames']
  for r in rows:
   if r['video_id']!=video:continue
   ident=file.stem+'-rep'+r['repetition_number'];person=int(r['person_id'])
   lo,hi=int(r['first_frame']),int(r['last_frame'])
   mask=(frames>=lo)&(frames<=hi);q=np.asarray(p[mask],float)
   reason=None
   if len(q)<6:reason='too_short'
   elif int(r['extra_person_in_cam'+str(cam)])>=3:reason='large_extra_person'
   else:
    valid=(conf[mask,5:].mean(1)>=.55)&np.isfinite(q[:,[5,6,11,12]]).all((1,2))
    if valid.mean()<.5:reason='low_confidence'
    # Keep timeline; short gaps interpolated once by prepare; do not compress time.
    q[~valid]=np.nan
    try:prepare(q)
    except ValueError as e:reason=str(e)
   if reason:excluded.append(dict(dataset='rehab',id=ident,reason=reason));continue
   view=r['cam17_orientation']
   view='front' if view=='front' else 'side' if view in ['side','profile'] else 'diagonal'
   if cam==18 and view!='diagonal':view='side' if view=='front' else 'front'
   exercise='squat' if r['exercise_id']=='6' else 'push_up'
   out.append(dict(dataset='rehab',subject='r'+str(person),split='train' if person<=6 else 'validation' if person<=8 else 'test',
    profile='squat' if exercise=='squat' else 'table_push_up',exercise=exercise,view=view,bad=1-int(r['correctness']),pose=q,id=ident))
 return out,excluded
def augment(rows):
 mapping=[4,-1,-1,-1,-1,7,12,8,13,9,14,16,21,17,22,18,23]
 root=ROOT/'data/rehab';out=[];rng=np.random.default_rng(42)
 for r in csv.DictReader((root/'Segmentation.csv').open(),delimiter=';'):
  if r['exercise_id'] not in ['3','6'] or r['correctness']!='1' or int(r['person_id'])>6 or r['mocap_erroneous']!='0':continue
  files=list((root/'3d_joints').rglob(r['video_id']+'*30fps.npy'))
  if not files:continue
  q=np.load(files[0],mmap_mode='r')[int(r['first_frame']):int(r['last_frame'])+1,:,:3]
  if len(q)<6:continue
  p=np.full((len(q),17,3),np.nan)
  for j,k in enumerate(mapping):
   if k>=0:p[:,j]=q[:,k]
  # REHAB mocap Y is vertical; yaw only, keeping gravity invariant.
  yaw=rng.uniform(-np.pi/2,np.pi/2)
  projected=np.stack([p[:,:,0]*np.cos(yaw)+p[:,:,2]*np.sin(yaw),-p[:,:,1]],axis=-1)
  try:a,b=prepare(projected)
  except ValueError:continue
  ex='squat' if r['exercise_id']=='6' else 'push_up'
  out.append(dict(dataset='rehab_mocap_yaw',subject='r'+r['person_id'],split='train',profile='squat' if ex=='squat' else 'table_push_up',exercise=ex,view=view_of(a),bad=0,pose=projected,id=r['video_id']+'-'+r['repetition_number']))
 return out
def auc(rows):
 if len(set(x['bad'] for x in rows))<2:return None
 return float(roc_auc_score([x['bad'] for x in rows],[x['deviation_score'] for x in rows]))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--evaluate-only',action='store_true');args=parser.parse_args()
 rows,excluded=collect();augmentation=augment(rows)
 bundle={'schema_version':1,'method':'good_only_dtw','normalization':'hip_center_torso_scale_anatomical_x_mirror','length':48,'counter_min_range':12,
  'threshold_policy':'Only participant-held-out GOOD calibration q95/q99; incorrect/bad and EC3D are evaluation only',
  'phase_order':['descending','bottom','ascending','top'],'joint_order':JOINTS,'profiles':{},
  'licenses':{'REHAB24-6':'CC BY-NC 4.0; academic/non-commercial research only','Mendeley kgbb3yn47p v3':'CC BY 4.0','EC3D':'evaluation only; no data redistributed; license unresolved'},
  'fit3d':'absent; skipped; no signup/download'}
 # Use view strata only if calibration has >=5 independent good repetitions from >=2 participants.
 if args.evaluate_only:bundle=json.loads((REPO/'ai/sigmate-ai-demo/artifacts/deviation/normal-bundle.json').read_text())
 for profile in ([] if args.evaluate_only else ['squat','push_up','table_push_up']):
  group={}
  for view in ['all','front','side','diagonal']:
   candidates=[r for r in rows if r['profile']==profile and not r['bad'] and r['split']=='train' and (view=='all' or r['view']==view)]
   cal=[r for r in rows if r['profile']==profile and not r['bad'] and r['split']=='validation' and (view=='all' or r['view']==view)]
   if len(candidates)<8 or len(cal)<5 or len(set(r['subject'] for r in cal))<2:continue
   counts=collections.Counter();train=[]
   for r in candidates:
    key=(r['subject'],r['view'])
    if counts[key]<20:train.append(prepare(r['pose']));counts[key]+=1
   # Augmentation capped; annotations from train subjects and correct repetitions only.
   aug=[r for r in augmentation if r['profile']==profile and (view=='all' or r['view']==view)][:24]
   train.extend(prepare(r['pose']) for r in aug)
   group[view]=fit(train,[prepare(r['pose']) for r in cal],candidates[0]['exercise'])
   group[view]['train_subjects']=sorted(set(r['subject'] for r in candidates))
   group[view]['calibration_subjects']=sorted(set(r['subject'] for r in cal))
   print('FIT',profile,view,len(train),len(cal),flush=True)
  if 'all' in group:bundle['profiles'][profile]=group
 path=REPO/'ai/sigmate-ai-demo/artifacts/deviation/normal-bundle.json'
 save_json(path,bundle)
 # Compact portable export; no raw sequence cache is committed.
 path.write_text(json.dumps(json.loads(path.read_text()),ensure_ascii=False,separators=(',',':'))+'\n')
 app=REPO/'apps/mobile/assets/deviation/normal-bundle.json';app.parent.mkdir(parents=True,exist_ok=True);app.write_bytes(path.read_bytes())
 predictions=[]
 for r in rows:
  if r['split']!='test':continue
  pred=DeviationPredictor(bundle,r['profile']).predict(r['pose'],r['exercise'])
  if pred['available']:
   predictions.append({k:v for k,v in r.items() if k!='pose'}|pred|{'annotated_view':r['view']})
 metrics=[]
 for dataset in ['mendeley','rehab']:
  for profile in ['squat','push_up','table_push_up']:
   for view in ['all','front','side','diagonal']:
    subset=[r for r in predictions if r['dataset']==dataset and r['profile']==profile and (view=='all' or r['annotated_view']==view)]
    if subset:metrics.append(dict(dataset=dataset,profile=profile,view=view,n=len(subset),good=sum(not r['bad'] for r in subset),bad=sum(r['bad'] for r in subset),auroc=auc(subset)))
 save_json(ROOT/'data/deviation-heldout-predictions.json',predictions)
 save_json(REPO/'docs/training/deviation-metrics.json',dict(metrics=metrics,exclusion_count=len(excluded),used=collections.Counter(r['dataset'] for r in rows),augmentation_train_good=len(augmentation),fit3d='absent/skipped'))
 save_json(REPO/'docs/training/deviation-exclusions.json',excluded)
 save_json(ROOT/'data/deviation-split.json',[{k:v for k,v in r.items() if k!='pose'} for r in rows])
 save_json(REPO/'docs/training/deviation-split.json',{'policy':'participant-disjoint train / good-calibration / test',
  'subjects':{dataset:{split:sorted(set(r['subject'] for r in rows if r['dataset']==dataset and r['split']==split)) for split in ['train','validation','test']} for dataset in ['mendeley','rehab']},
  'strata':dict(collections.Counter('/'.join([r['dataset'],r['split'],r['profile'],r['view'],'bad_eval_only' if r['bad'] else 'good']) for r in rows)),
  'full_repetition_manifest':'/workspace/training/data/deviation-split.json (local data, not committed)'})
 # Only dataset-independent synthetic inputs are exported as regression examples.
 from .synthetic import fixtures
 save_json(REPO/'apps/mobile/test/fixtures/deviation-synthetic.json',fixtures(bundle))
 print(json.dumps(metrics),flush=True)
if __name__=='__main__':main()
