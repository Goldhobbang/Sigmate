"""Sigmate trained good/bad inference on pose archives or uploaded videos."""
from pathlib import Path
from collections import deque
import hashlib,json,math,uuid
import numpy as np
from sigmate_pose_features_v2 import make_features,angle

class QualityModel:
    def __init__(self,model_dir=None,exercises=("push_up", "squat")):
        import torch

        self.torch = torch
        self.root=Path(model_dir or Path(__file__).parent/'sigmate_models_v2');self.models={};self.contracts={}
        torch.set_num_threads(4)
        for ex in exercises:
            c=json.loads((self.root/(ex+'_contract.json')).read_text());path=self.root/c['model_file']
            if c['exercise']!=ex or c['labels']!=['bad','good'] or c['schema_version']!='sigmate-quality-v2':raise ValueError('Model contract mismatch')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=c['model_sha256']:raise ValueError('Model checksum mismatch')
            self.models[ex]=torch.jit.load(str(path),map_location='cpu').eval();self.contracts[ex]=c
    def unable(self,exercise,reason):
        return dict(exercise=exercise,status='unable_to_assess',label=None,probability_good=None,feedback='운동 동작과 전신이 보이도록 촬영해 주세요.',reason=reason,specific_error_types=[],label_scope='clip',model_version=self.contracts[exercise]['model_version'])
    def predict_npz(self,path,exercise,windows=None):
        if exercise not in self.models:raise ValueError('exercise must be push_up or squat')
        try:
            windows=windows if windows is not None else eligible_windows(path,exercise)
            if not windows:return self.unable(exercise,'no_usable_motion_windows')
            vector,names,qc=make_features(path,windows,exercise);c=self.contracts[exercise]
            if names!=c['feature_names']:raise ValueError('Feature order mismatch')
            with self.torch.no_grad():p=float(self.models[exercise](self.torch.from_numpy(vector[c['selected_columns']][None,:]))[0,1])
            if not math.isfinite(p):raise ValueError('Non-finite model output')
            label='good' if p>=c['decision_threshold'] else 'bad';enough=qc['reliable_frames']/qc['source_frames']>=.2
            status=('correct' if label=='good' else 'needs_correction') if enough and abs(p-c['decision_threshold'])>=c['uncertainty_margin'] else 'unable_to_assess'
            message={'correct':'올바른 자세로 분류했습니다.','needs_correction':'교정이 필요한 자세로 분류했습니다.','unable_to_assess':'자세를 확실하게 판정하기 어렵습니다. 촬영 위치를 조정해 주세요.'}[status]
            return dict(exercise=exercise,status=status,label=label,probability_good=p,decision_threshold=c['decision_threshold'],feedback=message,reason='insufficient_pose_coverage' if not enough else 'uncertain_model_output' if status=='unable_to_assess' else 'model_prediction',specific_error_types=[],label_scope='clip',model_version=c['model_version'],quality=qc,label_source='supplied_dataset_labels',probability_is_calibrated=False)
        except (ValueError,KeyError,IndexError,FloatingPointError) as e:return self.unable(exercise,str(e))
    def analyze_video(self,path,exercise,work_dir=None,pose_model=None,max_seconds=None):
        if exercise not in self.models:raise ValueError('Unsupported exercise')
        root=Path(work_dir or self.root/'inference');root.mkdir(parents=True,exist_ok=True)
        target=root/(uuid.uuid4().hex+'.npz');extract_video(path,target,pose_model=pose_model,max_seconds=max_seconds)
        result=self.predict_npz(target,exercise);result['pose_archive']=str(target);result['source_video']=str(Path(path));(target.with_suffix('.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');return result

def longest_missing(mask):
    result=run=0
    for bad in ~mask:run=run+1 if bad else 0;result=max(result,run)
    return result

def eligible_windows(path,exercise):
    with np.load(path,allow_pickle=False) as z:
        world=z['world'];conf=np.minimum(z['visibility'],z['presence']);detected=z['detected'];boxes=z['selected_boxes'];fps=float(z['fps'])
    if fps!=15 or world.shape[1:]!=(33,3):raise ValueError('Invalid 15FPS pose archive')
    if len(world)<32:return []
    sets=[[11,13,15,23],[12,14,16,24]] if exercise=='push_up' else [[11,23,25,27],[12,24,26,28]]
    reliable=conf>=.5;torso=(conf[:,[11,12,23,24]]>=.3).all(axis=1);valid=detected&torso&np.isfinite(world).all(axis=(1,2))&(reliable[:,sets[0]].all(axis=1)|reliable[:,sets[1]].all(axis=1))
    centers=(boxes[:,:2]+boxes[:,2:])/2;jumps=np.r_[False,np.linalg.norm(np.diff(centers,axis=0),axis=1)>.2];valid[jumps]=False
    rows=[]
    for start in range(0,len(world)-31,8):
        end=start+32;mask=valid[start:end]
        if mask.sum()<29 or longest_missing(mask)>2 or jumps[start:end].any():continue
        rates=[reliable[start:end,j].all(axis=1).mean() for j in sets];side='left' if rates[0]>=rates[1] else 'right';indices=sets[0 if side=='left' else 1]
        if (mask&reliable[start:end,indices].all(axis=1)).sum()<29:continue
        triple=(indices[0],indices[1],indices[2]) if exercise=='push_up' else (indices[1],indices[2],indices[3])
        angles=angle(world[start:end],triple,conf[start:end])*180;usable=angles[mask&np.isfinite(angles)]
        if len(usable)<29 or np.percentile(usable,90)-np.percentile(usable,10)<15:continue
        rows.append(dict(start_frame=start,end_frame_exclusive=end,valid_frame_mask=mask.tolist(),preferred_side=side))
    return rows

def extract_video(path,destination,pose_model=None,max_seconds=None):
    import cv2,mediapipe as mp
    from mediapipe.tasks.python.vision import PoseLandmarker,PoseLandmarkerOptions,RunningMode
    model=Path(pose_model or Path(__file__).parent/'pose_landmarker_lite.task')
    if not model.exists():model=Path('/workspace/Sigmate/ai/sigmate-ai-demo/models/pose_landmarker_lite.task')
    if not model.is_file():raise FileNotFoundError('MediaPipe pose model missing: '+str(model))
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise ValueError('Video cannot be opened')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps<15:cap.release();raise ValueError('Video must have at least 15 FPS')
    opts=PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),running_mode=RunningMode.VIDEO,num_poses=3,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    try:landmarker=PoseLandmarker.create_from_options(opts)
    except Exception:cap.release();raise
    world=[];image=[];visibility=[];presence=[];detected=[];boxes=[];counts=[];index=0;sample=0;previous=None
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if max_seconds is not None and index >= math.ceil(max_seconds * fps):
                raise ValueError("Video exceeds the maximum duration")
            desired=round(sample*fps/15)
            if index<desired:index+=1;continue
            index+=1;scale=min(1,640/max(frame.shape[:2]))
            if scale<1:frame=cv2.resize(frame,(round(frame.shape[1]*scale),round(frame.shape[0]*scale)),interpolation=cv2.INTER_AREA)
            rgb=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));result=landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(sample*1000/15));sample+=1;candidates=[];counts.append(len(result.pose_landmarks or []))
            for j,pose in enumerate(result.pose_landmarks or []):
                body=[p for k,p in enumerate(pose) if k>=11 and p.visibility>=.5 and p.presence>=.5]
                if len(body)<8 or j>=len(result.pose_world_landmarks):continue
                pts=np.clip([[p.x,p.y] for p in body],0,1);box=np.r_[pts.min(axis=0),pts.max(axis=0)];area=float(np.prod(box[2:]-box[:2]));overlap=0.
                if previous is not None:
                    inter=float(np.prod(np.maximum(0,np.minimum(box[2:],previous[2:])-np.maximum(box[:2],previous[:2]))));old=float(np.prod(previous[2:]-previous[:2]));overlap=inter/max(area+old-inter,1e-8)
                candidates.append((area*(1+4*overlap),j,box))
            valid=bool(candidates);detected.append(valid)
            if valid:
                _,chosen,previous=max(candidates,key=lambda q:q[0]);pose=result.pose_landmarks[chosen]
                world.append([[p.x,p.y,p.z] for p in result.pose_world_landmarks[chosen]]);image.append([[p.x,p.y,p.z] for p in pose]);visibility.append([p.visibility for p in pose]);presence.append([p.presence for p in pose]);boxes.append(previous.copy())
            else:world.append(np.full((33,3),np.nan));image.append(np.full((33,3),np.nan));visibility.append(np.full(33,np.nan));presence.append(np.full(33,np.nan));boxes.append(np.full(4,np.nan))
        if sample<32:raise ValueError('Video needs at least 32 frames at 15 FPS')
        values=dict(world=np.asarray(world,dtype=np.float32),image=np.asarray(image,dtype=np.float32),visibility=np.asarray(visibility,dtype=np.float32),presence=np.asarray(presence,dtype=np.float32),detected=np.asarray(detected),selected_boxes=np.asarray(boxes,dtype=np.float32),pose_counts=np.asarray(counts),timestamps_ms=np.arange(sample)*1000/15,fps=np.float64(15))
        np.savez_compressed(destination,**values);return Path(destination)
    finally:cap.release();landmarker.close()

class LiveQuality:
    def __init__(self,model,exercise,confirm=3):
        if exercise not in model.models:raise ValueError('Unsupported exercise')
        self.model=model;self.exercise=exercise;self.confirm=confirm;self.frames=deque(maxlen=96);self.last_time=None;self.actor=None;self.tick=0;self.last=None;self.pending=None;self.count=0
    def reset(self):self.frames.clear();self.last=None;self.pending=None;self.count=0;self.tick=0
    def push(self,timestamp_ms,world,visibility,presence,box,track_id):
        if not isinstance(timestamp_ms,(int,float,np.number)) or not math.isfinite(timestamp_ms) or timestamp_ms<0:self.reset();return self.model.unable(self.exercise,'invalid_timestamp')
        if self.last_time is not None and timestamp_ms<=self.last_time:self.reset();return self.model.unable(self.exercise,'out_of_order_timestamp')
        gap=self.last_time is not None and abs(timestamp_ms-self.last_time-1000/15)>8;self.last_time=timestamp_ms
        if gap or track_id!=self.actor:self.reset();self.actor=track_id
        w=np.asarray(world,dtype=np.float32);v=np.asarray(visibility,dtype=np.float32);p=np.asarray(presence,dtype=np.float32);b=np.asarray(box,dtype=np.float32)
        if not track_id or w.shape!=(33,3) or v.shape!=(33,) or p.shape!=(33,) or b.shape!=(4,) or not np.isfinite(w).all() or not np.isfinite(b).all():self.reset();return self.model.unable(self.exercise,'insufficient_pose')
        if not np.isfinite(v).all() or not np.isfinite(p).all() or (v<0).any() or (v>1).any() or (p<0).any() or (p>1).any() or (b<0).any() or (b>1).any() or (b[:2]>b[2:]).any():self.reset();return self.model.unable(self.exercise,'invalid_landmark_input')
        core=([11,13,15,23],[12,14,16,24]) if self.exercise=='push_up' else ([11,23,25,27],[12,24,26,28]);c=np.minimum(v,p)
        if not (c[[11,12,23,24]]>=.3).all() or not any((c[list(j)]>=.5).all() for j in core):self.reset();return self.model.unable(self.exercise,'insufficient_landmarks')
        if self.frames and np.linalg.norm((b[:2]+b[2:])/2-(self.frames[-1][3][:2]+self.frames[-1][3][2:])/2)>.2:self.reset();return self.model.unable(self.exercise,'actor_tracking_jump')
        self.frames.append((w,v,p,b));self.tick+=1
        if len(self.frames)<32:return self.model.unable(self.exercise,'collecting_motion')
        if self.tick%8 and self.last is not None:return dict(self.last,timestamp_ms=float(timestamp_ms),prediction_age_ms=float(timestamp_ms-self.last['timestamp_ms']))
        import tempfile
        with tempfile.TemporaryDirectory(prefix='sigmate-live-') as temp:
            path=Path(temp)/'pose.npz';np.savez(path,world=np.stack([q[0] for q in self.frames]),visibility=np.stack([q[1] for q in self.frames]),presence=np.stack([q[2] for q in self.frames]),selected_boxes=np.stack([q[3] for q in self.frames]),detected=np.ones(len(self.frames),dtype=bool),fps=np.float64(15));result=self.model.predict_npz(path,self.exercise)
        state=result['status'];self.count=self.count+1 if state==self.pending and state!='unable_to_assess' else 1;self.pending=state
        if self.count<self.confirm:result=dict(result,status='unable_to_assess',reason='confirming_motion',feedback='운동 동작을 조금 더 보여 주세요.')
        result['label_scope']='rolling_clip_experimental';result['timestamp_ms']=float(timestamp_ms);result['live_validation_completed']=False;self.last=result;return result
