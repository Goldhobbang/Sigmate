"""MM-Fit participant-holdout baseline and bounded, validation-only improvements."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import warnings
import numpy as np
from .geometry import mmfit_pose, fill_gaps, features, primary, rep_windows, resample
from .counter import AdaptiveCounter
from .reference import build_reference, save_json, summarize, synthetic_bad, RULES, json_safe

PARTICIPANTS = {0:2,1:0,2:1,3:0,4:1,5:2,6:0,7:1,8:0,9:1,10:0,11:1,
                12:3,13:4,14:0,15:1,16:5,17:6,18:7,19:8,20:9}
SPLIT={"train":[0,1,5,6,7],"validation":[8],"test":[2,3,4,9]}
CONFIGS=[
 {"round":1,"change":"Baseline: mean-DTW template, fixed old angle gates",
  "adaptive":False,"min_range":18,"k":3.0,"robust":False},
 {"round":2,"change":"Counter only: adaptive hysteresis replaces fixed gates",
  "adaptive":True,"min_range":18,"k":3.0,"robust":False},
 {"round":3,"change":"Counter only: minimum observed range 18 -> 12 degrees",
  "adaptive":True,"min_range":12,"k":3.0,"robust":False},
 {"round":4,"change":"Normal envelope only: k 3.0 -> 2.5",
  "adaptive":True,"min_range":12,"k":2.5,"robust":False},
 {"round":5,"change":"Template aggregation only: aligned mean -> median",
  "adaptive":True,"min_range":12,"k":2.5,"robust":True},
]

def guard(start,root=Path("/workspace/training")):
    if time.time()-start>=6*3600:raise TimeoutError("six-hour budget reached")
    usage=int(subprocess.check_output(["du","-sk",str(root)],text=True).split()[0])*1024
    if usage>15_000_000_000:raise RuntimeError("15 GB disk cap reached")
    if os.statvfs(root).f_bavail*os.statvfs(root).f_frsize<10_000_000_000:
        raise RuntimeError("less than 10 GB available")
    return usage

def split_for(subject):
    return next(k for k,v in SPLIT.items() if subject in v)

def load_sets(root):
    sets=[];audit=[]
    for labels in sorted(Path(root).rglob("w??_labels.csv")):
        workout=labels.stem.split("_")[0]
        subject=PARTICIPANTS[int(workout[1:])]
        f2=labels.with_name(workout+"_pose_2d.npy")
        f3=labels.with_name(workout+"_pose_3d.npy")
        frames,pose=mmfit_pose(np.load(f2,mmap_mode="r"),2)
        frame3,pose3=mmfit_pose(np.load(f3,mmap_mode="r"),3)
        with labels.open() as stream:
            for row in csv.reader(stream):
                if len(row)!=4 or row[3] not in {"squats","pushups"}:continue
                start,end,reps=map(int,row[:3]);exercise="squat" if row[3]=="squats" else "push_up"
                use=(frames>=start)&(frames<=end)
                use3=(frame3>=start)&(frame3<=end)
                p=fill_gaps(pose[use]);p3=fill_gaps(pose3[use3])
                if len(p)<15:continue
                # Zero/degenerate coordinates are invalid, not zero-error joints.
                signal=primary(features(p),exercise)
                valid=float(np.isfinite(signal).mean())
                item=dict(workout=workout,subject=subject,split=split_for(subject),
                          start=start,end=end,expected=reps,exercise=exercise,
                          pose=p,pose3=p3,frames=frames[use])
                sets.append(item)
                audit.append({k:v for k,v in item.items() if k not in {"pose","pose3","frames"}}|
                             {"pose_frames":len(p),"valid_primary_fraction":valid,
                              "pose3_frames":len(p3)})
    if not sets:raise ValueError("no squat/pushup sets found")
    return sets,audit

def count_set(pose,exercise,config):
    signal=primary(features(pose),exercise)
    if config["adaptive"]:
        c=AdaptiveCounter(min_range=config["min_range"])
        for value in signal:c.update(value)
        return c.count
    from sigmate_ai.counting import RepCounter, AngleGate, observe_phase
    c=RepCounter(confirm_frames=4)
    runtime=json.loads((Path(__file__).resolve().parents[3]/"configs/pose_runtime.json").read_text())
    gate=AngleGate(**runtime[exercise])
    for value in signal:
        valid=bool(np.isfinite(value))
        c.update(stable=valid,observed=observe_phase(float(value),gate,c.phase) if valid else None)
    return c.repetitions

def get_reps(sets,split):
    reps={"squat":[],"push_up":[]};meta=[]
    for s in sets:
        if s["split"]!=split:continue
        windows,_=rep_windows(s["pose"],s["exercise"])
        accepted=0
        for a,b in windows:
            p=s["pose"][a:b]
            if np.isfinite(p[:,5:]).mean()<.97:continue
            sig=primary(features(p),s["exercise"])
            if np.nanpercentile(sig,90)-np.nanpercentile(sig,10)<18:continue
            if b-a<18 or b-a>240:continue
            reps[s["exercise"]].append(p);accepted+=1
        meta.append({"workout":s["workout"],"start":s["start"],"exercise":s["exercise"],
                     "detected_windows":len(windows),"accepted_candidates":accepted,
                     "expected_for_audit_only":s["expected"]})
    return reps,meta

def evaluate(sets,reps,refs,split,config,limit=30):
    count_rows=[]
    for s in sets:
        if s["split"]!=split:continue
        got=count_set(s["pose"],s["exercise"],config)
        count_rows.append({"workout":s["workout"],"subject":s["subject"],
          "exercise":s["exercise"],"start":s["start"],"expected":s["expected"],
          "predicted":got,"absolute_error":abs(got-s["expected"])})
    counting={}
    for exercise in ["squat","push_up","all"]:
        rows=[r for r in count_rows if exercise=="all" or r["exercise"]==exercise]
        counting[exercise]={"sets":len(rows),"mae":float(np.mean([r["absolute_error"] for r in rows])),
                           "exact_set_accuracy":float(np.mean([r["absolute_error"]==0 for r in rows])),
                           "expected_reps":sum(r["expected"] for r in rows),
                           "predicted_reps":sum(r["predicted"] for r in rows)}
    confusion={};joint_tp=joint_fp=joint_fn=0;samples=0;normal_fp=0;normal_n=0
    for exercise in ["squat","push_up"]:
        types=[r[0] for r in RULES[exercise]]
        for name in types:confusion[name]={"tp":0,"fp":0,"fn":0}
        pool=reps[exercise]
        # Deterministic evenly-spaced evaluation subset; no fit on these subjects.
        indices=np.unique(np.linspace(0,len(pool)-1,min(limit,len(pool)),dtype=int))
        for index in indices:
            p=pool[index]
            for kind in [None]+types:
                q=p if kind is None else synthetic_bad(p,exercise,kind,severity=1)
                report=summarize(q,refs[exercise]);pred={e["type"] for e in report["errors"]}
                truth={kind} if kind else set();samples+=1
                if kind is None:normal_n+=1;normal_fp+=bool(pred)
                for name in types:
                    confusion[name]["tp"]+=int(name in pred and name in truth)
                    confusion[name]["fp"]+=int(name in pred and name not in truth)
                    confusion[name]["fn"]+=int(name not in pred and name in truth)
                pj={j for e in report["errors"] for j in e["joint_indices"]}
                tj=set(next(r[3] for r in RULES[exercise] if r[0]==kind)) if kind else set()
                joint_tp+=len(pj&tj);joint_fp+=len(pj-tj);joint_fn+=len(tj-pj)
    for c in confusion.values():
        c["f1"]=2*c["tp"]/max(2*c["tp"]+c["fp"]+c["fn"],1)
        c["precision"]=c["tp"]/max(c["tp"]+c["fp"],1)
        c["recall"]=c["tp"]/max(c["tp"]+c["fn"],1)
    tp=sum(c["tp"] for c in confusion.values());fp=sum(c["fp"] for c in confusion.values())
    fn=sum(c["fn"] for c in confusion.values())
    return {"counting":counting,"synthetic_bad":{"samples":samples,
            "macro_f1":float(np.mean([c["f1"] for c in confusion.values()])),
            "micro_f1":2*tp/max(2*tp+fp+fn,1),"by_type":confusion,
            "candidate_normal_false_positive_rate":normal_fp/max(normal_n,1),
            "joint_precision":joint_tp/max(joint_tp+joint_fp,1),
            "joint_recall":joint_tp/max(joint_tp+joint_fn,1),
            "joint_f1":2*joint_tp/max(2*joint_tp+joint_fp+joint_fn,1)}},count_rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("/workspace/training/data/mmfit"))
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[3]/"artifacts"/"mmfit")
    parser.add_argument("--docs",type=Path,default=Path("/workspace/training/Sigmate/docs/training"))
    parser.add_argument("--start-utc",default=None,
                        help="Original setup/download start (ISO UTC); preserved across rounds")
    args=parser.parse_args()
    from datetime import datetime
    stamp=Path("/workspace/training/logs/start-utc.txt")
    start_text=args.start_utc or (stamp.read_text().strip() if stamp.is_file() else None)
    if start_text is None:
        raise ValueError("--start-utc must include the setup/download start time")
    start=datetime.fromisoformat(start_text).timestamp()
    args.docs.mkdir(parents=True,exist_ok=True);guard(start)
    warnings.filterwarnings("ignore",message="Mean of empty slice")
    warnings.filterwarnings("ignore",message="Degrees of freedom")
    print("Loading participant-disjoint sets",flush=True)
    sets,audit=load_sets(args.data);save_json(args.docs/"dataset-audit.json",{"split":SPLIT,"sets":audit})
    pools={};meta={}
    for split in SPLIT:pools[split],meta[split]=get_reps(sets,split)
    save_json(args.docs/"segmentation-audit.json",meta)
    print("Candidate reps:",{s:{e:len(v) for e,v in p.items()} for s,p in pools.items()},flush=True)
    models={};rounds=[];best=None;improved=False
    for config in CONFIGS:
        guard(start);tick=time.perf_counter()
        key=config["robust"]
        if key not in models:
            models[key]={e:build_reference(pools["train"][e],e,config["k"],config["robust"])
                         for e in ["squat","push_up"]}
        refs={e:dict(r,k=config["k"]) for e,r in models[key].items()}
        metrics,rows=evaluate(sets,pools["validation"],refs,"validation",config)
        score=(metrics["counting"]["all"]["mae"],-metrics["synthetic_bad"]["macro_f1"])
        if best is None or score<best["score"]:
            if best is not None and (best["score"][0]-score[0]>=.05 or best["score"][1]-score[1]>=.01):
                improved=True
            best={"config":config,"refs":refs,"score":score}
        record={"config":config,"validation":metrics,"seconds":time.perf_counter()-tick}
        rounds.append(record);save_json(args.docs/f"round-{config['round']}.json",record)
        print("ROUND",config["round"],json.dumps(json_safe(metrics),ensure_ascii=False),flush=True)
        if config["round"]==3 and not improved:
            print("Early stop: no meaningful validation improvement in three rounds",flush=True);break
    guard(start)
    metrics,rows=evaluate(sets,pools["test"],best["refs"],"test",best["config"],limit=50)
    for e,ref in best["refs"].items():
        ref.update(training_subjects=SPLIT["train"],validation_subjects=SPLIT["validation"],
                   test_subjects=SPLIT["test"],selected_round=best["config"]["round"],
                   counter={"min_range":best["config"]["min_range"],"fraction":.35,"confirm":2})
        save_json(args.output/f"{e}.json",ref)
    # 3D angles are rotation-invariant; export a separate auxiliary reference, never mix with 2D.
    aux={}
    for exercise in ["squat","push_up"]:
        fs=[]
        for s in sets:
            if s["split"]=="train" and s["exercise"]==exercise and len(s["pose3"])>20:
                windows,_=rep_windows(s["pose3"],exercise)
                fs.extend(resample(features(s["pose3"][a:b])[:,:6]) for a,b in windows)
        if fs:aux[exercise]={"rotation_invariant_angle_names":["left_knee","right_knee","left_elbow",
                        "right_elbow","left_hip","right_hip"],
                        "mean":np.nanmean(fs,axis=0),"std":np.nanstd(fs,axis=0),"candidate_reps":len(fs)}
    save_json(args.output/"world3d-angles.json",{"space":"Human3.6M 3D; auxiliary, not live 2D thresholds",
                                              "references":aux})
    save_json(args.docs/"test-metrics.json",{"selected_round":best["config"]["round"],"metrics":metrics,
                    "counting_rows":rows,"elapsed_seconds":time.time()-start,"disk_bytes":guard(start),
                    "test_policy":"test subjects evaluated once after validation-only selection"})
    with (args.docs/"counting-test.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=["# MM-Fit improvement rounds","",
           "Selection uses validation subject 8 only. Test participants 2, 3, 4, 9 are held out.",
           "Each round changes one setting from the preceding round; max 5 rounds / 6 hours.",
           "No expert quality labels: candidate-normal distributions and geometric synthetic bad only.","",
           "| Round | Change | Validation count MAE | Exact sets | Synthetic macro F1 |",
           "|---|---|---:|---:|---:|"]
    for r in rounds:
        m=r["validation"];c=r["config"]
        lines.append(f'| {c["round"]} | {c["change"]} | {m["counting"]["all"]["mae"]:.3f} | '
                     f'{m["counting"]["all"]["exact_set_accuracy"]:.3f} | {m["synthetic_bad"]["macro_f1"]:.3f} |')
    lines+=["",f'Selected round: {best["config"]["round"]}.',
            "","Final held-out test metrics: see test-metrics.json.",
            "Synthetic F1/localization is not real-user form accuracy. 2D viewpoint/occlusion limits remain.",
            "Good repetitions are not certified: the dataset has no form-quality labels."]
    (args.docs/"rounds.md").write_text("\n".join(lines)+"\n")
    print("FINAL TEST",json.dumps(json_safe(metrics)),flush=True)

if __name__=="__main__":main()
