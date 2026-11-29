"""Good-only phase/joint normal envelopes. No binary classifier or bad-label fitting."""
import numpy as np
from sigmate_ai.coach.geometry import normalize,resample,features,dtw_features,dtw,fill_gaps,primary,JOINTS
from sigmate_ai.coach.reference import finite_mean,finite_std,json_safe
PHASES=['descending','bottom','ascending','top']
PHASE_KO=['내려갈 때','바닥 구간에서','올라갈 때','정점 구간에서']
NAMES={5:'왼쪽 어깨',6:'오른쪽 어깨',7:'왼쪽 팔꿈치',8:'오른쪽 팔꿈치',9:'왼쪽 손목',10:'오른쪽 손목',11:'왼쪽 엉덩이',12:'오른쪽 엉덩이',13:'왼쪽 무릎',14:'오른쪽 무릎',15:'왼쪽 발목',16:'오른쪽 발목'}
ANGLE_JOINTS=[[13],[14],[7],[8],[11],[12],[5,6],[11,12],[13,14],[7,8],[11,12]]
def prepare(pose):
 p=fill_gaps(np.asarray(pose,float),max_gap=10)
 if len(p)<6:raise ValueError('too_short')
 coverage=np.isfinite(p[:,5:]).all(-1).mean()
 if coverage<.65:raise ValueError('low_joint_coverage')
 return resample(normalize(p)),resample(features(p))
def view_of(p):
 p=np.asarray(p); width=np.linalg.norm(p[:,5]-p[:,6],axis=-1)
 ratio=float(finite_mean(width))
 return 'front' if ratio>=.65 else 'side' if ratio<.30 else 'diagonal'
def aligned(p,f,m):
 target=np.asarray(m['pose_mean'],float)
 distance,path=dtw(dtw_features(p),dtw_features(target))
 a=np.full_like(target,np.nan);af=np.full((48,11),np.nan)
 for t in range(48):
  ix=[i for i,j in path if j==t]
  if ix:a[t]=finite_mean(p[ix],axis=0);af[t]=finite_mean(f[ix],axis=0)
 return distance,a,af
def phases(f,exercise):
 signal=primary(f,exercise); bottom=int(np.nanargmin(signal))
 bottom=max(8,min(39,bottom))
 out=np.zeros(48,dtype=int);out[bottom+4:]=2;out[max(4,bottom-3):bottom+4]=1
 out[:4]=3;out[-4:]=3
 return out
def residual(p,f,m):
 distance,a,af=aligned(p,f,m)
 dp=a-np.asarray(m['pose_mean'],dtype=float);df=af-np.asarray(m['feature_mean'],dtype=float)
 zp=dp/np.asarray(m['pose_std'],dtype=float);zf=df/np.asarray(m['feature_std'],dtype=float)
 score=np.sqrt(finite_mean(zp*zp,axis=-1))
 # Coordinates plus attached anatomical angles. Missing features do not become zero evidence.
 for j in range(5,17):
  ix=[i for i,js in enumerate(ANGLE_JOINTS) if j in js]
  if ix:score[:,j]=np.sqrt((score[:,j]**2+finite_mean(zf[:,ix]**2,axis=-1))/2)
 phase=np.asarray(m['phases']);s=np.full((4,12),np.nan);signed=np.full((4,12,2),np.nan);angles=np.full((4,12),np.nan)
 for ph in range(4):
  mask=phase==ph;s[ph]=np.sqrt(finite_mean(score[mask,5:]**2,axis=0));signed[ph]=finite_mean(dp[mask,5:],axis=0)
  for j in range(5,17):
   ix=[i for i,js in enumerate(ANGLE_JOINTS[:6]) if j in js]
   if ix:angles[ph,j-5]=float(finite_mean(df[mask][:,ix]))
 return distance,s,signed,angles
def finite_quantile(values,percentile):
 a=np.asarray(values,float);out=np.full(a.shape[1:],np.nan)
 for ix in np.ndindex(out.shape):
  v=a[(slice(None),)+ix];v=v[np.isfinite(v)]
  if len(v):out[ix]=np.percentile(v,percentile)
 return out
def fit(train,calibration,exercise):
 if len(train)<8 or len(calibration)<5:raise ValueError('Insufficient independent good participants')
 # Deterministic cap prevents populous participants dominating template fitting.
 ps=np.asarray([a for a,b in train]);fs=np.asarray([b for a,b in train])
 m={'pose_mean':finite_mean(ps,axis=0),'feature_mean':finite_mean(fs,axis=0)}
 aps=[];afs=[]
 for p,f in train:
  _,a,af=aligned(p,f,m);aps.append(a);afs.append(af)
 m.update(pose_mean=finite_mean(aps,axis=0),feature_mean=finite_mean(afs,axis=0),
  pose_std=np.maximum(finite_std(aps,axis=0),.10),
  feature_std=np.maximum(finite_std(afs,axis=0),[8,8,8,8,10,10,7,8,.12,.18,.10]))
 m['phases']=phases(m['feature_mean'],exercise)
 scores=np.asarray([residual(p,f,m)[1] for p,f in calibration])
 m['q95']=np.maximum(finite_quantile(scores,95),.1)
 m['q99']=np.maximum(finite_quantile(scores,99),.1)
 raw=np.asarray([finite_mean(np.sort(s[np.isfinite(s)])[-2:]) for s in scores])
 m['overall_q95']=max(float(np.percentile(raw,95)),.1)
 m['overall_q99']=max(float(np.percentile(raw,99)),.1)
 m.update(train_good_reps=len(train),calibration_good_reps=len(calibration),exercise=exercise)
 return json_safe(m)
def feedback(j,ph,xy,da,score,q95):
 subject=NAMES[j]+('가' if j in [5,6,7,8,11,12] else '이')
 dx,dy=xy;direction='down' if dy>=0 else 'up';word='아래' if dy>=0 else '위'
 if abs(dx)>abs(dy):
  inward=(dx<0 if j%2 else dx>0);direction='inward' if inward else 'outward';word='안쪽' if inward else '바깥쪽'
 if j in [7,8,13,14] and np.isfinite(da) and abs(da)>8:
  direction='less_flexion' if da>0 else 'more_flexion';detail='덜 굽혀짐' if da>0 else '더 굽혀짐'
  cue=f'{PHASE_KO[ph]} {subject} 기준보다 {detail}'
 else:cue=f'{PHASE_KO[ph]} {subject} 기준보다 {word} 방향으로 어긋남'
 return {'joint':JOINTS[j],'phase':PHASES[ph],'direction':direction,'cue':cue,'joint_indices':[j],
  'joints':[JOINTS[j]],'type':'deviation','signed_xy':json_safe(xy),'signed_angle':json_safe(da),
  'score':float(score),'threshold_q95':float(q95)}
class DeviationPredictor:
 def __init__(self,bundle,profile=None):
  import json
  from pathlib import Path
  self.bundle=json.loads(Path(bundle).read_text()) if isinstance(bundle,(str,Path)) else bundle
  if self.bundle.get('schema_version')!=1 or self.bundle.get('method')!='good_only_dtw':raise ValueError('Unsupported deviation schema')
  self.profile=profile
 def predict(self,pose,exercise):
  try:p,f=prepare(pose)
  except ValueError as e:return {'available':False,'reason':str(e),'deviation_score':None,'joint_phase_feedback':[],'errors':[]}
  profile=self.profile or exercise;view=view_of(p)
  group=self.bundle['profiles'].get(profile)
  if not group:return {'available':False,'reason':'unsupported_profile','deviation_score':None,'joint_phase_feedback':[],'errors':[]}
  key=view if view in group else 'all';m=group[key]
  distance,s,xy,da=residual(p,f,m)
  q95=np.asarray(m['q95'],dtype=float);q99=np.asarray(m['q99'],dtype=float)
  raw=float(np.nanmean(np.sort(s[np.isfinite(s)])[-2:]))
  candidates=[]
  for ph in range(4):
   for k in range(12):
    # In profile views lateral knee deviation is not observable.
    if view=='side' and k+5 in [13,14] and abs(xy[ph,k,0])>abs(xy[ph,k,1]):continue
    if np.isfinite(s[ph,k]) and s[ph,k]>q95[ph,k]:
     candidates.append((s[ph,k]/q95[ph,k],ph,k))
  selected=[];used=set()
  for _,ph,k in sorted(candidates,reverse=True):
   if k in used:continue
   selected.append(feedback(k+5,ph,xy[ph,k],da[ph,k],s[ph,k],q95[ph,k]));used.add(k)
   if len(selected)==2:break
  peaks=np.array([max(s[:,k][np.isfinite(s[:,k])],default=-np.inf) for k in range(12)])
  ranking=np.argsort(peaks)[::-1]+5
  return json_safe({'available':True,'profile':profile,'view':view,'template_view':key,
   'deviation_score':100*raw/m['overall_q95'],'score_q99':100*m['overall_q99']/m['overall_q95'],
   'dtw_distance':distance,'joint_phase_scores':s,'joint_phase_feedback':selected,'errors':selected,
   'joint_ranking':ranking,'score_meaning':'100 = good calibration q95; not a probability'})
