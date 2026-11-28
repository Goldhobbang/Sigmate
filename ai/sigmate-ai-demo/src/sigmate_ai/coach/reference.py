"""Portable reference artifacts, signed deviations, and Korean cue mapping."""
from pathlib import Path
import json
import numpy as np
from .geometry import features, normalize, resample, dtw, dtw_features, primary, JOINTS, FEATURES

# Direction is the signed feature residual relative to the aligned reference.
RULES = {
 "squat": [
  ("shallow", [0,1], 1, [13,14], "더 깊이 앉아요!"),
  ("knees_in", [8], -1, [13,14], "무릎을 더 바깥으로!"),
  ("torso_lean", [6], 1, [5,6,11,12], "상체를 조금 더 세워요!"),
 ],
 "push_up": [
  ("short_rom", [2,3], 1, [7,8], "가슴을 더 내려요!"),
  ("hips_sag", [10], 1, [11,12], "엉덩이를 더 올려요!"),
  ("hips_high", [10], -1, [11,12], "엉덩이를 조금 내려요!"),
  ("elbows_out", [9], 1, [7,8], "팔꿈치를 몸쪽으로!"),
 ],
}
FLOOR = np.array([8,8,8,8,10,10,7,8,.12,.18,.10])

def json_safe(value):
    if isinstance(value,np.ndarray):return json_safe(value.tolist())
    if isinstance(value,(list,tuple)):return [json_safe(x) for x in value]
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(np.floating,float)):return float(value) if np.isfinite(value) else None
    return value

def save_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(json_safe(data),ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")

def build_reference(reps,exercise,k=3,robust=False):
    if len(reps)<3:raise ValueError(f"{exercise}: too few reference candidates")
    poses=np.array([resample(normalize(r)) for r in reps])
    fs=np.array([resample(features(r)) for r in reps])
    # Initial mean followed by a DTW alignment pass (a small barycenter update).
    center=np.nanmedian(poses,axis=0) if robust else np.nanmean(poses,axis=0)
    center_f=np.nanmedian(fs,axis=0) if robust else np.nanmean(fs,axis=0)
    aligned=[];aligned_f=[];distances=[]
    target=dtw_features(center)
    for p,f in zip(poses,fs):
        distance,path=dtw(dtw_features(p),target)
        ap=np.full_like(center,np.nan);af=np.full_like(center_f,np.nan)
        for t in range(len(center)):
            ix=[i for i,j in path if j==t]
            if ix:ap[t]=np.nanmean(p[ix],axis=0);af[t]=np.nanmean(f[ix],axis=0)
        aligned.append(ap);aligned_f.append(af);distances.append(distance)
    reducer=np.nanmedian if robust else np.nanmean
    mean=reducer(np.array(aligned),axis=0)
    mean_f=reducer(np.array(aligned_f),axis=0)
    std=np.maximum(np.nanstd(aligned_f,axis=0),FLOOR)
    return {
      "schema_version":1,"exercise":exercise,"space":"image_2d_pixels",
      "joint_order":JOINTS,"feature_names":FEATURES,"length":48,
      "normalization":"hip_center_torso_scale_anatomical_x_mirror",
      "quality_labels":"unavailable; unlabelled MM-Fit candidate-normal repetitions",
      "reference_count":len(reps),"k":k,"persistence_frames":4,
      "pose_mean":np.round(mean,5),"pose_std":np.round(np.nanstd(aligned,axis=0),5),
      "feature_mean":np.round(mean_f,5),"feature_std":np.round(std,5),
      "dtw_distance_q95":float(np.percentile(distances,95)),
      "distance_distribution":np.round(np.percentile(distances,[5,25,50,75,95,99]),5),
    }

def signed_errors(pose,reference):
    p=resample(pose);f=features(p)
    target=np.asarray(reference["pose_mean"],float)
    distance,path=dtw(dtw_features(p),dtw_features(target))
    aligned=np.full((len(target),len(FEATURES)),np.nan)
    joint=np.full_like(target,np.nan);norm=normalize(p)
    for t in range(len(target)):
        ix=[i for i,j in path if j==t]
        if ix:
            aligned[t]=np.nanmean(f[ix],axis=0)
            joint[t]=np.nanmean(norm[ix],axis=0)-target[t]
    return distance,aligned-np.asarray(reference["feature_mean"]),joint

def error_flags(delta,reference):
    """Return directional per-frame flags with bottom-phase gating for depth."""
    delta=np.asarray(delta,float)
    mean=np.asarray(reference["feature_mean"],float)
    std=np.asarray(reference["feature_std"],float)
    if delta.ndim==1:delta=delta[None]
    flags={}
    for name,idx,sign,joints,cue in RULES[reference["exercise"]]:
        ratio=sign*delta[:,idx]/std[:,idx]
        # Unobservable features remain false (e.g. occluded knee/ankle).
        valid=np.all(np.isfinite(ratio),axis=1)
        count=np.isfinite(ratio).sum(axis=1)
        average=np.divide(np.nansum(ratio,axis=1),count,out=np.zeros(len(ratio)),where=count>0)
        flag=valid & (average>reference["k"])
        if name in {"shallow","short_rom"} and len(delta)==len(mean):
            angle=np.mean(mean[:,idx],axis=1)
            flag &= angle <= np.percentile(angle,45)
        flags[name]=flag
    return flags

def summarize(pose,reference,k_frames=None):
    distance,delta,joint=signed_errors(pose,reference)
    flags=error_flags(delta,reference)
    # Resampling changes frame duration: express persistence in original frames.
    required=k_frames or max(1,int(np.ceil(reference["persistence_frames"]*48/len(pose))))
    errors=[]
    for name,idx,sign,joints,cue in RULES[reference["exercise"]]:
        run=0;best=0
        for flag in flags[name]:
            run=run+1 if flag else 0;best=max(best,run)
        if best>=required:
            errors.append({"type":name,"joints":[JOINTS[j] for j in joints],
                           "joint_indices":joints,"cue":cue,"direction":sign,
                           "signed_error":float(np.nanmean(delta[:,idx])),
                           "aligned_frames":best})
    return {"dtw_distance":distance,"outside_distance_range":distance>reference["dtw_distance_q95"],
            "errors":errors,"signed_feature_errors":json_safe(np.nanmean(delta,axis=0)),
            "signed_joint_errors":json_safe(np.nanmean(joint,axis=0))}

def synthetic_bad(pose,exercise,kind,severity=1.0):
    """Perturb actual joints, not labels or feature scores. Evaluation is synthetic."""
    p=np.array(pose,float,copy=True)
    s=(p[:,5]+p[:,6])/2;h=(p[:,11]+p[:,12])/2
    scale=np.linalg.norm(s-h,axis=-1)
    if kind in {"shallow","short_rom"}:
        # Move low-angle frames toward the extended endpoint geometry.
        endpoints=(p[0]+p[-1])/2
        f=primary(features(p),exercise)
        span=max(float(np.nanmax(f)-np.nanmin(f)),1)
        weight=np.clip((np.nanmax(f)-f)/span,0,1)*min(.85,.6*severity)
        p=p*(1-weight[:,None,None])+endpoints*weight[:,None,None]
    elif kind=="knees_in":
        mid=(p[:,13]+p[:,14])/2
        for j in [13,14]:p[:,j]=mid+(p[:,j]-mid)*max(.05,1-.7*severity)
    elif kind=="torso_lean":
        direction=np.where((p[:,5,0]-p[:,6,0])<0,-1.,1.)
        for j in range(11):p[:,j,0]+=direction*scale*.65*severity
    elif kind in {"hips_sag","hips_high"}:
        sign=1 if kind=="hips_sag" else -1
        p[:,11:13,1]+=sign*scale[:,None]*.5*severity
    elif kind=="elbows_out":
        center=(p[:,7]+p[:,8])/2
        for j in [7,8]:p[:,j]=center+(p[:,j]-center)*(1+1.4*severity)
    else:raise ValueError(kind)
    return p

class LiveCoach:
    """Online monotone reference matching; full DTW runs when a rep completes."""
    def __init__(self, reference, fps=30, counter_options=None):
        from .counter import AdaptiveCounter
        self.ref=reference;self.counter=AdaptiveCounter(fps=fps,**(counter_options or {}))
        self.fps=fps;self.buffer=[];self.events=[];self.pending={};self.phase=0
        self.frame=0;self.last_summary=None;self.recent=[]
        self.mean=np.asarray(reference["feature_mean"])
        self.template=np.asarray(reference["pose_mean"])
        self.phase_primary=primary(self.mean,reference["exercise"])
        self.bottom=int(np.argmin(self.phase_primary))

    def reset(self):
        self.__init__(self.ref,self.fps,{"min_range":self.counter.min_range,
                                      "fraction":self.counter.fraction,"confirm":self.counter.confirm})

    def update(self,pose):
        self.frame+=1;f=features(pose);v=float(primary(f,self.ref["exercise"]))
        valid=np.isfinite(v) and np.isfinite(pose[5:]).mean()>.7
        completed=self.counter.update(v if valid else None)
        if not valid:
            self.pending.clear()
            if self.counter.gap>self.fps*.4:self.buffer.clear();self.phase=0
            return {"count":self.counter.count,"phase":self.counter.phase,"cues":[],
                    "joints":[],"stable":False,"signed_errors":None,"summary":None}
        self.buffer.append(np.array(pose))
        if len(self.buffer)>self.fps*12:self.buffer=self.buffer[-int(self.fps*12):]
        # Use the descending/ascending half selected by observed velocity.
        self.recent.append(v);self.recent=self.recent[-5:]
        descending=len(self.recent)<3 or self.recent[-1]<=self.recent[0]
        lo,hi=(0,self.bottom+1) if descending else (self.bottom,len(self.mean))
        phase=lo+int(np.argmin(np.abs(self.phase_primary[lo:hi]-v)))
        delta=f-self.mean[phase]
        one_ref=dict(self.ref,feature_mean=self.mean[phase:phase+1],feature_std=
                     np.asarray(self.ref["feature_std"])[phase:phase+1])
        flags=error_flags(delta,one_ref);cues=[];joints=[]
        for name,idx,sign,js,cue in RULES[self.ref["exercise"]]:
            flag=bool(flags[name][0])
            if name in {"shallow","short_rom"}:
                flag=flag and abs(phase-self.bottom)<max(3,len(self.mean)//5)
            self.pending[name]=self.pending.get(name,0)+1 if flag else 0
            if self.pending[name]>=self.ref["persistence_frames"]:
                cues.append(cue);joints+=js
        summary=None
        if completed and len(self.buffer)>=12:
            summary=summarize(np.array(self.buffer),self.ref)
            summary.update(rep=self.counter.count,end_frame=self.frame,
                           start_frame=self.frame-len(self.buffer)+1)
            self.events.append(summary);self.last_summary=summary
            self.buffer=self.buffer[-3:];self.pending.clear();self.phase=0
        return {"count":self.counter.count,"phase":self.counter.phase,"cues":cues,
                "joints":sorted(set(joints)),"stable":True,
                "signed_errors":json_safe(delta),"summary":summary}

def load_reference(path):
    ref=json.loads(Path(path).read_text(encoding="utf-8"))
    if ref.get("schema_version")!=1:raise ValueError("Unsupported reference schema")
    return ref
