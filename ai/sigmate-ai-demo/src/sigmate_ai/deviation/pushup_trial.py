"""One predeclared push-up experiment: median instead of mean templates.

Same existing Mendeley participant split/cap as v1, good-only fit/calibration.
No EgoExo download, no bad/test-driven hyperparameter tuning or deployment.
"""
import collections,copy,json,hashlib,time
from pathlib import Path
import numpy as np
from .model import prepare,aligned,phases,residual,finite_quantile,DeviationPredictor
from .rehab26 import ensure_clock,guard,ROOT,REPO,RUN,DOCS,BASE,summary,sha256
from sigmate_ai.coach.reference import finite_mean,finite_std,json_safe,save_json
def fit_robust(train,calibration,exercise):
 if len(train)<8 or len(calibration)<5:raise ValueError("Insufficient good data")
 ps=np.asarray([p for p,f in train]);fs=np.asarray([f for p,f in train])
 m={"pose_mean":finite_quantile(ps,50),"feature_mean":finite_quantile(fs,50)}
 aps=[];afs=[]
 for p,f in train:
  _,a,af=aligned(p,f,m);aps.append(a);afs.append(af)
 m.update(pose_mean=finite_quantile(aps,50),feature_mean=finite_quantile(afs,50),
  pose_std=np.maximum(finite_std(aps,axis=0),.10),
  feature_std=np.maximum(finite_std(afs,axis=0),[8,8,8,8,10,10,7,8,.12,.18,.10]))
 m["phases"]=phases(m["feature_mean"],exercise)
 scores=np.asarray([residual(p,f,m)[1] for p,f in calibration])
 m["q95"]=np.maximum(finite_quantile(scores,95),.1)
 m["q99"]=np.maximum(finite_quantile(scores,99),.1)
 raw=np.asarray([finite_mean(np.sort(s[np.isfinite(s)])[-2:]) for s in scores])
 m.update(overall_q95=max(float(np.percentile(raw,95)),.1),overall_q99=max(float(np.percentile(raw,99)),.1),
  train_good_reps=len(train),calibration_good_reps=len(calibration),exercise=exercise,
  estimator="coordinate/angle median; one aligned update; same std floors and good q95/q99 as v1")
 return json_safe(m)
def load():
 split=json.loads((REPO/"docs/training/mendeley-split.json").read_text())["subjects"]
 rows=[]
 for r in json.loads((ROOT/"data/mendeley/repetitions.json").read_text()):
  if r["exercise"]!="push_up":continue
  role=next(k for k,v in split.items() if r["subject"] in v)
  if role!="test" and r["label"]:continue
  with np.load(ROOT/"data/mendeley/reps"/r["file"],allow_pickle=False) as d:p=np.asarray(d["pose"],float)
  pp,ff=prepare(p)
  rows.append(dict(subject=r["subject"],split=role,view=r["view"],bad=int(r["label"]),id=r["file"],pose=p,prepared=(pp,ff)))
 return rows
def main():
 ensure_clock()
 RUN.mkdir(parents=True,exist_ok=True);DOCS.mkdir(parents=True,exist_ok=True);guard()
 base=json.loads(BASE.read_text());base_hash=sha256(BASE);rows=load()
 bundle=copy.deepcopy(base);group={}
 for view in ["all","front","side","diagonal"]:
  candidates=[r for r in rows if r["split"]=="train" and not r["bad"] and (view=="all" or r["view"]==view)]
  calibration=[r for r in rows if r["split"]=="validation" and not r["bad"] and (view=="all" or r["view"]==view)]
  assert len({r["subject"] for r in calibration})>=2
  counts=collections.Counter();chosen=[]
  for r in candidates:
   key=(r["subject"],r["view"])
   if counts[key]<20:chosen.append(r);counts[key]+=1
  group[view]=fit_robust([r["prepared"] for r in chosen],[r["prepared"] for r in calibration],"push_up")
  group[view].update(train_subjects=sorted({r["subject"] for r in chosen}),calibration_subjects=sorted({r["subject"] for r in calibration}),view=view)
  print("FIT_PUSHUP",view,len(chosen),len(calibration),flush=True);guard()
 bundle["profiles"]["push_up"]=group
 bundle["pushup_experiment"]={"change":"mean -> median only","source":"Mendeley cached good MediaPipe repetitions","selection":"single predeclared candidate, no bad-based tuning","egoexo":"User confirmed no approved access; free openly downloadable datasets only"}
 file=RUN/"pushup-median.json";file.write_text(json.dumps(bundle,ensure_ascii=False,separators=(",",":"),allow_nan=False)+chr(10))
 save_json(RUN/"pushup-frozen.json",dict(sha256=sha256(file),frozen_at=time.time()))
 predictions=[]
 for model_name,model in [("baseline",DeviationPredictor(base)),("median",DeviationPredictor(bundle))]:
  for r in rows:
   if r["split"]!="test":continue
   pred=model.predict(r["pose"],"push_up")
   assert pred["available"]
   predictions.append({k:r[k] for k in ["subject","view","bad","id"]}|dict(model=model_name,deviation_score=pred["deviation_score"]))
 report={}
 for name in ["baseline","median"]:
  rs=[r for r in predictions if r["model"]==name]
  report[name]=dict(all=summary(rs),by_view={v:summary([r for r in rs if r["view"]==v]) for v in ["front","side","diagonal"]},
    by_person={str(s):summary([r for r in rs if r["subject"]==s]) for s in sorted({r["subject"] for r in rs})})
 save_json(DOCS/"pushup-metrics.json",report)
 save_json(ROOT/"data/rehab26/pushup-heldout-predictions.json",predictions)
 save_json(DOCS/"pushup-fit.json",dict(source="Mendeley v3 CC BY 4.0, existing pose cache",change="Mean -> median template only; cap/order/splits/floors/threshold policy held constant",
  fit_by_view={v:dict(train_good=m["train_good_reps"],calibration_good=m["calibration_good_reps"],train_subjects=m["train_subjects"],calibration_subjects=m["calibration_subjects"]) for v,m in group.items()},
  model_sha256=sha256(file),deployed_baseline_unchanged=sha256(BASE)==base_hash,egoexo_access="User confirmed not approved; not used"))
 assert sha256(BASE)==base_hash
 print("PUSHUP_RESULT",json.dumps(report),flush=True)
if __name__=="__main__":main()
