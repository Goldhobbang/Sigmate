"""REHAB26 good-only experiment; fixed five-person holdout, frozen bad evaluation.

All caches/results live below /workspace/training. Deployed model is never overwritten.
"""
from __future__ import annotations
import argparse, collections, copy, csv, datetime, hashlib, json, shutil, subprocess, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from .model import prepare, fit, DeviationPredictor
from sigmate_ai.coach.geometry import MEDIAPIPE, features, primary
from sigmate_ai.coach.counter import AdaptiveCounter
from sigmate_ai.coach.reference import save_json

ROOT = Path("/workspace/training")
REPO = ROOT / "Sigmate"
DATA = ROOT / "data/rehab26"
RUN = ROOT / "runs/reference-v2"
LOG = ROOT / "logs/reference-v2"
DOCS = REPO / "docs/training/rehab26"
BASE = REPO / "ai/sigmate-ai-demo/artifacts/deviation/normal-bundle.json"
REGIONS = {
 "ERR_KNEES_INSIDE": {13,14,15,16},
 "ERR_TORSO_TO_SIDE": {5,6,11,12},
 "ERR_SHALLOW_SQUAT": {11,12,13,14},
 "ERR_KNEES_FORWARD": {13,14},
 "ERR_LIFTED_HEELS": {15,16},
}
def ensure_clock():
 LOG.mkdir(parents=True,exist_ok=True)
 path=LOG/"start.json"
 if not path.exists():
  with path.open("x") as f:
   json.dump(dict(start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    max_seconds=21600,max_rounds=5,disk_cap_bytes=15_000_000_000),f)
def guard(extra=0):
 start=json.loads((LOG/"start.json").read_text())
 began=datetime.datetime.fromisoformat(start["start_utc"]).timestamp()
 if time.time()-began>=start["max_seconds"]:raise TimeoutError("six-hour total budget")
 used=int(subprocess.check_output(["du","-sk",str(ROOT)],text=True).split()[0])*1024
 if used+extra>=start["disk_cap_bytes"]:raise RuntimeError("15GB disk cap")
 return used
def sha256(path):
 with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def fetch_file(url,path,md5):
 path=Path(path)
 if path.exists():
  with path.open("rb") as f:
   if hashlib.file_digest(f,"md5").hexdigest()==md5:return
  raise ValueError("Existing download checksum mismatch: "+path.name)
 with urllib.request.urlopen(url,timeout=180) as inp,path.open("wb") as out:
  h=hashlib.md5()
  while block:=inp.read(1024*1024):out.write(block);h.update(block)
 if h.hexdigest()!=md5:raise ValueError("Download checksum mismatch")
def download():
 DATA.mkdir(parents=True,exist_ok=True)
 if not (DATA/"record.json").exists():
  with urllib.request.urlopen("https://zenodo.org/api/records/23018128",timeout=120) as f:record=json.load(f)
  save_json(DATA/"record.json",record)
 record=json.loads((DATA/"record.json").read_text())
 assert record["metadata"]["license"]["id"]=="cc-by-nc-4.0"
 files={f["key"]:f for f in record["files"]}
 for name in ["Segmentation.csv","Segmentation.txt","Error_types.csv","joint_names.txt"]:
  f=files[name];fetch_file(f["links"]["self"],DATA/name,f["checksum"].split(":")[-1])
 if (DATA/"cache-complete.json").exists():return
 f=files["jointSequences-mediapipe.zip"];path=DATA/f["key"]
 if not path.exists():guard(f["size"])
 fetch_file(f["links"]["self"],path,f["checksum"].split(":")[-1])
def preprocess():
 if (DATA/"cache-complete.json").exists():return
 guard()
 cache=DATA/"poses";cache.mkdir(exist_ok=True)
 audit=[];archive=DATA/"jointSequences-mediapipe.zip"
 with zipfile.ZipFile(archive) as z:
  members=sorted([i for i in z.infolist() if i.filename.startswith("mediapipe/ex6/") and i.filename.endswith("_2d.npy")],key=lambda i:i.filename)
  assert len(members)==15,"Expected 5 subjects x 3 cameras"
  for n,item in enumerate(members):
   dest=cache/(Path(item.filename).stem+".npz")
   if not dest.exists():
    current=DATA/"current-joints.npy"
    try:
     with z.open(item) as src,current.open("wb") as dst:shutil.copyfileobj(src,dst,1024*1024)
     raw=np.load(current,mmap_mode="r",allow_pickle=False)
     assert raw.ndim==3 and raw.shape[1:]==(33,4)
     c=np.asarray(raw[:,MEDIAPIPE,3],np.float32)
     p=np.asarray(raw[:,MEDIAPIPE,:2],np.float32)
     p[c<.45]=np.nan
     np.savez_compressed(dest,poses=p,confidence=c,fps=np.asarray(30))
     del raw
    finally:
     if current.exists():current.unlink()
   with np.load(dest,allow_pickle=False) as d:
    audit.append(dict(member=item.filename,frames=len(d["poses"]),cache=dest.name,bytes=dest.stat().st_size,sha256=sha256(dest)))
   print("CACHE",n+1,15,flush=True)
   if n%4==0:guard()
 save_json(DATA/"cache-complete.json",dict(clips=audit,video_downloaded=False,space="published MediaPipe Full v0.10.20 pixel x/y; estimated, not mocap GT"))
 archive.unlink()
def parse_correctness(score):
 if str(score) not in ["1","5"]:raise ValueError("REHAB26 uses 1=correct, 5=incorrect")
 return int(str(score)=="5")

def view_bucket(angle):
 a=abs(float(angle))
 return "front" if a<22.5 else "side" if a>=67.5 else "diagonal"
def fold_roles(subjects,index):
 """All cameras/angles/repetitions of a participant stay in exactly one role."""
 n=len(subjects);assert n==5
 test={subjects[index]}
 calibration={subjects[(index+1)%n],subjects[(index+2)%n]}
 train=set(subjects)-test-calibration
 assert not (train&calibration or train&test or calibration&test)
 return train,calibration,test
def read_rows():
 annotations=[r for r in csv.DictReader((DATA/"Segmentation.csv").open(),delimiter=";") if r["exercise_id"]=="6"]
 persons=sorted({r["person"] for r in annotations})
 mapping={p:"p%02d"%(i+1) for i,p in enumerate(persons)}
 save_json(DATA/"subject-map.json",mapping)
 out=[];excluded=[];clips={}
 for n,name in enumerate(persons):
  for cam in [1,2,3]:
   file=DATA/"poses"/f"ex6_{name}_cam{cam}_2d.npz"
   with np.load(file,allow_pickle=False) as d:p=np.array(d["poses"],float);c=np.array(d["confidence"],float)
   clips[(mapping[name],cam)]=p
   for r in annotations:
    if r["person"]!=name:continue
    assert r["correctness_score"] in ["1","5"]
    lo,hi=int(r["first_frame"]),int(r["last_frame"])
    angle=[0,45,90][cam-1]-float(r["person_orientation"])
    ident=f'{mapping[name]}-c{cam}-o{r["person_orientation"]}-r{r["repetition_number"]}'
    q=p[lo:min(hi+1,len(p))].copy();conf=c[lo:min(hi+1,len(p))]
    meta=dict(id=ident,subject=mapping[name],camera=cam,orientation=float(r["person_orientation"]),angle=angle,
     view=view_bucket(angle),bad=parse_correctness(r["correctness_score"]),original_score=int(r["correctness_score"]),
     intended_error=r["error_description"],additional_errors=r["additional_errors"],
     start=lo,end=hi,physical_rep=f'{mapping[name]}-o{r["person_orientation"]}-r{r["repetition_number"]}')
    if len(q)<6:
     excluded.append(dict(meta,reason="too_short_or_outside_pose_sequence"));continue
    reliable=(conf[:,5:].mean(1)>=.55)&np.isfinite(q[:,[5,6,11,12]]).all((1,2))
    if reliable.mean()<.5:
     excluded.append(dict(meta,reason="under_50_percent_reliable_frames"));continue
    q[~reliable]=np.nan
    try:pp,ff=prepare(q)
    except ValueError as e:
     excluded.append(dict(meta,reason=str(e)));continue
    if not meta["bad"] and (meta["intended_error"] or meta["additional_errors"]):
     excluded.append(dict(meta,reason="correct_label_conflicts_with_error_annotation"));continue
    out.append(dict(meta,pose=q,prepared=(pp,ff),reliable_fraction=float(reliable.mean())))
 return out,excluded,annotations,mapping,clips
def balanced_train(rows,subjects,view):
 group=collections.defaultdict(list)
 for r in rows:
  if r["subject"] in subjects and not r["bad"] and (view=="all" or r["view"]==view):
   group[(r["subject"],r["view"])].append(r)
 rng=np.random.default_rng(2609)
 # Same 20-repetition cap as the prior model; fixed random sampling avoids only early orientations.
 chosen=[]
 for key,items in sorted(group.items()):
  ix=rng.permutation(len(items))[:20];chosen.extend(items[int(i)] for i in ix)
 assert all(not r["bad"] for r in chosen)
 return chosen
def train_all(rows,base):
 subjects=sorted({r["subject"] for r in rows});assert len(subjects)==5
 paths=[];split_audit=[]
 for fold in range(5):
  guard()
  train,cal,test=fold_roles(subjects,fold);bundle=copy.deepcopy(base);group={}
  for view in ["all","front","side","diagonal"]:
   fit_rows=balanced_train(rows,train,view)
   cal_rows=[r for r in rows if r["subject"] in cal and not r["bad"] and (view=="all" or r["view"]==view)]
   if len(fit_rows)<8 or len(cal_rows)<5 or len({r["subject"] for r in cal_rows})<2:continue
   assert not ({r["subject"] for r in fit_rows}&{r["subject"] for r in cal_rows})
   group[view]=fit([r["prepared"] for r in fit_rows],[r["prepared"] for r in cal_rows],"squat")
   group[view].update(train_subjects=sorted(train),calibration_subjects=sorted(cal),view=view,
    source="REHAB26-ViewAngles correct repetitions only")
   print("FIT_FOLD",fold+1,view,len(fit_rows),len(cal_rows),flush=True)
  assert "all" in group
  bundle["profiles"]["squat"]=group
  bundle["licenses"]["REHAB26-ViewAngles"]="CC BY-NC 4.0; noncommercial research only; DOI 10.5281/zenodo.23018128"
  bundle["experiment"]=dict(name="rehab26-only-squat",fold=fold,train=sorted(train),calibration=sorted(cal),test=sorted(test),
   data_policy="Only REHAB26 correct train fit; disjoint correct calibration q95/q99. Incorrect repetitions and error types never fit or tune anything.",
   push_up_policy="Unchanged previous model; EgoExo-Fitness approval not verified")
  path=RUN/f"fold-{fold+1}.json"
  path.write_text(json.dumps(bundle,ensure_ascii=False,separators=(",",":"),allow_nan=False)+chr(10))
  paths.append(path)
  split_audit.append(dict(fold=fold+1,train=sorted(train),calibration=sorted(cal),test=sorted(test),
    train_good=sum(r["subject"] in train and not r["bad"] for r in rows),
    calibration_good=sum(r["subject"] in cal and not r["bad"] for r in rows),
    test_reps=sum(r["subject"] in test for r in rows),model_sha256=sha256(path)))
 save_json(RUN/"frozen-models.json",dict(frozen_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=split_audit))
 save_json(DOCS/"splits.json",split_audit)
 return paths
def summary(rows):
 if not rows:return None
 def auc():
  labels=[r["bad"] for r in rows]
  return float(roc_auc_score(labels,[r["deviation_score"] for r in rows])) if len(set(labels))==2 else None
 good=[r for r in rows if not r["bad"]];bad=[r for r in rows if r["bad"]]
 return dict(n=len(rows),good=len(good),bad=len(bad),auroc=auc(),
  good_above_q95=float(np.mean([r["deviation_score"]>100 for r in good])) if good else None,
  bad_above_q95=float(np.mean([r["deviation_score"]>100 for r in bad])) if bad else None,
  good_median=float(np.median([r["deviation_score"] for r in good])) if good else None,
  bad_median=float(np.median([r["deviation_score"] for r in bad])) if bad else None)
def evaluate_new(rows,paths,base):
 # All models and threshold hashes have been sealed before any incorrect sequence is scored.
 assert (RUN/"frozen-models.json").exists()
 baseline=DeviationPredictor(base);predictions=[]
 for fold,path in enumerate(paths):
  candidate=DeviationPredictor(path);test=set(candidate.bundle["experiment"]["test"])
  for r in rows:
   if r["subject"] not in test:continue
   for name,model in [("baseline",baseline),("rehab26",candidate)]:
    tick=time.perf_counter();pred=model.predict(r["pose"],"squat");ms=(time.perf_counter()-tick)*1000
    if not pred["available"]:raise ValueError("Unexpected post-filter abstention")
    keep={k:r[k] for k in ["id","subject","camera","orientation","angle","view","bad","intended_error","additional_errors","physical_rep"]}
    predictions.append(dict(keep,model=name,fold=fold+1,deviation_score=pred["deviation_score"],
     ranking=pred["joint_ranking"],cue_count=len(pred["joint_phase_feedback"]),inference_ms=ms,
     inferred_view=pred["view"],feedback=pred["joint_phase_feedback"]))
  print("EVALUATED_FOLD",fold+1,flush=True);guard()
 save_json(DATA/"heldout-predictions.json",predictions)
 report={}
 for model in ["baseline","rehab26"]:
  subset=[r for r in predictions if r["model"]==model]
  report[model]=dict(all=summary(subset),
    by_view={v:summary([r for r in subset if r["view"]==v]) for v in ["front","side","diagonal"]},
    by_person={s:summary([r for r in subset if r["subject"]==s]) for s in sorted({r["subject"] for r in rows})},
    by_error={e:summary([r for r in subset if not r["bad"] or e==r["intended_error"]]) for e in REGIONS},
    mean_inference_ms=float(np.mean([r["inference_ms"] for r in subset])),
    view_bucket_accuracy=float(np.mean([r["inferred_view"]==r["view"] for r in subset])))
  error_rows=[r for r in subset if r["bad"] and r["intended_error"] in REGIONS]
  report[model]["localization_proxy"]=dict(n=len(error_rows),
    top1=float(np.mean([bool(set(r["ranking"][:1])&REGIONS[r["intended_error"]]) for r in error_rows])),
    top2=float(np.mean([bool(set(r["ranking"][:2])&REGIONS[r["intended_error"]]) for r in error_rows])),
    warning="Coarse instruction-to-region proxy, not manual joint GT. Lifted heels uses ankle proxy because shared17 has no heel.")
 # Average synchronized views per physical repetition, never pretend they are independent people.
 for model in report:
  grouped=collections.defaultdict(list)
  for r in predictions:
   if r["model"]==model:grouped[r["physical_rep"]].append(r)
  avg=[dict(g[0],deviation_score=float(np.mean([r["deviation_score"] for r in g]))) for g in grouped.values()]
  report[model]["physical_rep_view_averaged"]=summary(avg)
 save_json(DOCS/"metrics.json",report)
 return report
def counting(annotations,mapping,clips):
 rows=[]
 for name,pseudo in mapping.items():
  for angle in sorted({r["person_orientation"] for r in annotations if r["person"]==name},key=float):
   rs=[r for r in annotations if r["person"]==name and r["person_orientation"]==angle]
   lo=min(int(r["first_frame"]) for r in rs);hi=max(int(r["last_frame"]) for r in rs)
   for cam in [1,2,3]:
    p=clips[(pseudo,cam)][lo:hi+1];c=AdaptiveCounter(fps=30,min_range=12)
    for value in primary(features(p),"squat"):c.update(value)
    rows.append(dict(subject=pseudo,camera=cam,orientation=float(angle),expected=len(rs),count=c.count,error=abs(c.count-len(rs))))
 save_json(DOCS/"counting.json",dict(policy="unchanged counter min_range=12; complete orientation blocks contain all correct/incorrect reps",blocks=len(rows),
  mae=float(np.mean([r["error"] for r in rows])),exact_accuracy=float(np.mean([r["error"]==0 for r in rows])),rows=rows))
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--prepare-only",action="store_true");args=parser.parse_args()
 ensure_clock()
 RUN.mkdir(parents=True,exist_ok=True);DOCS.mkdir(parents=True,exist_ok=True)
 download();preprocess()
 if args.prepare_only:return
 base=json.loads(BASE.read_text());base_hash=sha256(BASE)
 rows,excluded,annotations,mapping,clips=read_rows()
 save_json(DATA/"exclusions.json",excluded)
 save_json(DATA/"rep-manifest.json",[{k:v for k,v in r.items() if k not in ["pose","prepared"]} for r in rows])
 save_json(DOCS/"data-audit.json",dict(record="https://zenodo.org/records/23018128",license="CC BY-NC 4.0",
  raw_physical_reps=len(annotations),raw_camera_reps=len(annotations)*3,accepted_camera_reps=len(rows),excluded_camera_reps=len(excluded),
  exclusion_reasons=dict(collections.Counter(r["reason"] for r in excluded)),
  accepted_good=sum(not r["bad"] for r in rows),accepted_bad=sum(r["bad"] for r in rows),
  per_subject={s:dict(collections.Counter("bad" if r["bad"] else "good" for r in rows if r["subject"]==s)) for s in sorted({r["subject"] for r in rows})},
  extraction="Official MediaPipe Full 0.10.20, shared17 pixel x/y, no RGB download or new detector extraction",
  egoexo="User confirmed no approval; not downloaded or trained; free open datasets only",fit3d="No account/signup/download",
  baseline_sha256=base_hash,quality_filter="visibility>=.45; mean body confidence>=.55; reliable core frames>=50%; prepare coverage>=65%"))
 paths=train_all(rows,base)
 report=evaluate_new(rows,paths,base)
 counting(annotations,mapping,clips)
 # Publish preselected fold 1, never the fold with best bad/test AUROC.
 target=REPO/"ai/sigmate-ai-demo/artifacts/deviation/rehab26-experiment.json"
 shutil.copyfile(paths[0],target)
 assert sha256(BASE)==base_hash,"Deployed baseline must stay unchanged"
 print("RESULT",json.dumps({name:r["all"] for name,r in report.items()}),flush=True)
if __name__=="__main__":main()
