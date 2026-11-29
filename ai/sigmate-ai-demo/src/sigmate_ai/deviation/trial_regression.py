"""Fixed-candidate regression checks; never tune a model from these outcomes."""
import copy,json,collections,time
from pathlib import Path
import numpy as np
from .rehab26 import ensure_clock,guard,ROOT,REPO,RUN,DOCS,BASE,summary,sha256,REGIONS
from .model import DeviationPredictor
from .train import collect,Safe
from sigmate_ai.coach.reference import save_json
from sigmate_ai.coach.train import load_sets,count_set
def main():
 ensure_clock();guard()
 # Fold 1 was selected before any held-out outcomes, not picked for performance.
 bundle=json.loads((RUN/"fold-1.json").read_text())
 pupil=json.loads((RUN/"pushup-median.json").read_text())
 bundle["profiles"]["push_up"]=pupil["profiles"]["push_up"]
 bundle["pushup_experiment"]=pupil["pushup_experiment"]
 bundle["deployment_status"]="EXPERIMENT ONLY; default app/demo model preserved"
 bundle["data_access_policy"]="Freely downloadable public datasets only; user confirmed no EgoExo approval. No restricted data used."
 path=REPO/"ai/sigmate-ai-demo/artifacts/deviation/reference-v2-experiment.json"
 path.write_text(json.dumps(bundle,ensure_ascii=False,separators=(",",":"),allow_nan=False)+chr(10))
 old=REPO/"ai/sigmate-ai-demo/artifacts/deviation/rehab26-experiment.json"
 if old.exists():old.unlink() # Own intermediate experimental export; local fold models retained.
 models={"baseline":DeviationPredictor(BASE),"experimental":DeviationPredictor(path)}
 rows,_=collect();out=[]
 for label,model in models.items():
  profilers={p:DeviationPredictor(model.bundle,p) for p in ["squat","push_up","table_push_up"]}
  for r in rows:
   if r["split"]!="test":continue
   p=profilers[r["profile"]].predict(r["pose"],r["exercise"])
   if p["available"]:out.append(dict(dataset=r["dataset"],profile=r["profile"],view=r["view"],subject=r["subject"],model=label,bad=r["bad"],deviation_score=p["deviation_score"]))
 report={}
 for model in models:
  report[model]={}
  for data,profile in [("mendeley","squat"),("mendeley","push_up"),("rehab","squat"),("rehab","table_push_up")]:
   rs=[r for r in out if r["model"]==model and r["dataset"]==data and r["profile"]==profile]
   report[model][data+"/"+profile]=summary(rs)
 assert report["baseline"]["rehab/table_push_up"]==report["experimental"]["rehab/table_push_up"],"Unchanged table-push-up profile regression"
 save_json(DOCS/"previous-cohort-regression.json",report)
 # Exactly the unchanged old counting policy on the same MM-Fit test sets.
 sets,_=load_sets(ROOT/"data/mmfit");config={"adaptive":True,"min_range":12}
 errors=[]
 for s in sets:
  if s["split"]!="test":continue
  n=count_set(s["pose"],s["exercise"],config)
  errors.append(dict(exercise=s["exercise"],expected=s["expected"],count=n,absolute_error=abs(n-s["expected"])))
 save_json(DOCS/"mmfit-counting.json",dict(sets=len(errors),mae=float(np.mean([r["absolute_error"] for r in errors])),
   unchanged_counter=True,results=errors))
 # External, coarse instruction-to-region localization, using original BODY25 mapping.
 with (ROOT/"data/ec3d/data_3D.pickle").open("rb") as f:d=Safe(f).load()
 groups=collections.defaultdict(list);mapping=[0,16,15,18,17,5,2,6,3,7,4,12,9,13,10,14,11]
 for i,row in enumerate(d["labels"]):
  if row[0]=="SQUAT":groups[tuple(row[:4])].append(i)
 ec={}
 regions={2:{15,16},3:{13,14},4:{11,12,13,14},5:{5,6,11,12}}
 for name,model in models.items():
  hits=[]
  for (_,sub,lab,rep),ix in groups.items():
   if int(lab) not in regions:continue
   order=np.argsort(d["labels"][ix,4].astype(int));ix=np.array(ix)[order]
   q=d["poses"][ix].transpose(0,2,1)[:,mapping]
   up=np.nanmedian(q[:,0]-(q[:,15]+q[:,16])/2,axis=0);vertical=int(np.argmax(np.abs(up)));horizontal=0 if vertical!=0 else 1
   p=np.stack([q[:,:,horizontal],-np.sign(up[vertical])*q[:,:,vertical]],axis=-1)
   pred=model.predict(p,"squat")
   if pred["available"]:hits.append((bool(set(pred["joint_ranking"][:1])&regions[int(lab)]),bool(set(pred["joint_ranking"][:2])&regions[int(lab)])))
  ec[name]=dict(n=len(hits),top1=float(np.mean([x[0] for x in hits])),top2=float(np.mean([x[1] for x in hits])))
 save_json(DOCS/"ec3d-regression.json",dict(policy="Coarse instruction-to-region proxy only; all EC3D external, no fitting/calibration",results=ec))
 # Dataset-independent examples only; never export captured/derived individual poses.
 from .synthetic import fixtures
 save_json(RUN/"synthetic-oracle.json",fixtures(bundle))
 assert sha256(BASE)==json.loads((DOCS/"data-audit.json").read_text())["baseline_sha256"]
 assert sha256(BASE)==sha256(REPO/"apps/mobile/assets/deviation/normal-bundle.json")
 print("REGRESSION",json.dumps(report),flush=True)
 print("MMFIT_MAE",float(np.mean([r["absolute_error"] for r in errors])),flush=True)
if __name__=="__main__":main()
