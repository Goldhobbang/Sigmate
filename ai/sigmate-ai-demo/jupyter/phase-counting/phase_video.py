"""MediaPipe extraction and offline video counting, using the same causal features."""
from pathlib import Path
import hashlib,json,math
import numpy as np
from phase_features import AngleObserver,ActorContinuity,archive_observations
from phase_model import PhaseModel
from phase_counter import PhaseCounter,COUNTER_VERSION

POSE_SHA256='59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'
PIPELINE_VERSION='side-actor-angle-lite-v3'
SUPPORTED_ARCHIVE_VERSIONS=('side-actor-angle-lite-v2',PIPELINE_VERSION)
DEFAULT_SAMPLE_FPS=15.
DEFAULT_POSE=Path(__file__).parent/'pose_landmarker_lite.task'


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _box(p):
    q=np.asarray(p)[:,:2];return np.r_[np.nanmin(q,axis=0),np.nanmax(q,axis=0)]


def _iou(a,b):
    area=lambda x:float(np.maximum(x[2:]-x[:2],0).prod())
    overlap=float(np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod())
    return overlap/max(area(a)+area(b)-overlap,1e-9)


class PoseExtractor:
    def __init__(self,exercise,pose_model=DEFAULT_POSE):
        import mediapipe as mp
        from mediapipe.tasks.python.vision import PoseLandmarker,PoseLandmarkerOptions,RunningMode
        if exercise not in ('push_up','squat'):raise ValueError('Unsupported exercise')
        if not Path(pose_model).is_file() or sha256(pose_model)!=POSE_SHA256:raise ValueError('Pose model missing or checksum mismatch')
        self.mp=mp;self.exercise=exercise;self.previous=None;self.last_seen=None;self.version=mp.__version__
        self.continuity=ActorContinuity()
        self.landmarker=PoseLandmarker.create_from_options(PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model)),running_mode=RunningMode.VIDEO,
            num_poses=3,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5))

    def close(self):self.landmarker.close()

    def extract(self,frame,timestamp):
        import cv2
        height,width=frame.shape[:2];scale=min(1.,640/max(height,width))
        if scale<1:frame=cv2.resize(frame,(round(width*scale),round(height*scale)),interpolation=cv2.INTER_AREA)
        rgb=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        result=self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb),round(timestamp*1000))
        candidates=[]
        for idx,lm in enumerate(result.pose_landmarks):
            p=np.asarray([[x.x,x.y,x.z] for x in lm],np.float32)
            visibility=np.asarray([x.visibility for x in lm],np.float32)
            presence=np.asarray([x.presence for x in lm],np.float32)
            observer=AngleObserver(self.exercise)
            o=observer.update(p,visibility,presence,timestamp,width/height,True)
            if o.angle is None:continue
            box=_box(p);area=float(np.maximum(box[2:]-box[:2],0).prod())
            overlap=_iou(self.previous,box) if self.previous is not None else 0.
            score=area*(1+4*overlap)*o.confidence
            candidates.append((score,idx,p,visibility,presence,box))
        if not candidates:
            return dict(image=np.full((33,3),np.nan,np.float32),visibility=np.zeros(33,np.float32),presence=np.zeros(33,np.float32),detected=False,selected_boxes=np.full(4,np.nan,np.float32),identity_break=False,pose_counts=len(result.pose_landmarks))
        _,idx,p,vis,pres,box=max(candidates,key=lambda c:c[0])
        interrupted=self.continuity.update(p,vis,pres,timestamp)
        self.previous=box;self.last_seen=timestamp
        return dict(image=p,visibility=vis,presence=pres,detected=True,selected_boxes=box.astype(np.float32),identity_break=bool(interrupted),pose_counts=len(result.pose_landmarks))


def extract_video(video,exercise,destination,*,pose_model=DEFAULT_POSE,sample_fps=DEFAULT_SAMPLE_FPS,progress=None):
    import cv2
    cv2.setNumThreads(1);video=Path(video);destination=Path(destination)
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]) if hasattr(cv2,'CAP_PROP_N_THREADS') else cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release();cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError('Video cannot be opened')
    fps=float(cap.get(cv2.CAP_PROP_FPS));width=cap.get(cv2.CAP_PROP_FRAME_WIDTH);height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not (math.isfinite(fps) and fps>0 and width>0 and height>0 and 0<sample_fps<=60):cap.release();raise ValueError('Invalid video metadata or sample FPS')
    effective=min(fps,sample_fps);extractor=None;rows=[];times=[];index=0;sample=0
    try:
        extractor=PoseExtractor(exercise,pose_model)
        while True:
            ok,frame=cap.read()
            if not ok:break
            if index<round(sample*fps/effective):index+=1;continue
            timestamp=index/fps;index+=1;sample+=1
            rows.append(extractor.extract(frame,timestamp));times.append(timestamp*1000)
            if progress and sample%50==0:progress(timestamp)
        if not rows:raise ValueError('Video has no frames')
        arrays={key:np.asarray([r[key] for r in rows]) for key in rows[0]}
        arrays.update(timestamps_ms=np.asarray(times),fps=np.asarray(effective),aspect_ratio=np.asarray(width/height),
                      pipeline_version=np.asarray(PIPELINE_VERSION),pose_model_sha256=np.asarray(POSE_SHA256),
                      mediapipe_version=np.asarray(extractor.version),exercise=np.asarray(exercise),source_video_sha256=np.asarray(sha256(video)))
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_suffix('.partial.npz');np.savez_compressed(temporary,**arrays);temporary.replace(destination)
        return dict(frames=len(rows),duration_seconds=index/fps,observed_frames=int(arrays['detected'].sum()),archive=str(destination),mediapipe_version=extractor.version)
    finally:
        cap.release()
        if extractor is not None:extractor.close()


def count_archive(path,model,*,view='side'):
    if view!='side':raise ValueError('This model requires a side-view confirmation')
    with np.load(path,allow_pickle=False) as z:
        if str(z['pipeline_version']) not in SUPPORTED_ARCHIVE_VERSIONS or str(z['pose_model_sha256'])!=POSE_SHA256 or str(z['exercise'])!=model.exercise:raise ValueError('Pose archive contract mismatch')
        extraction_pipeline=str(z['pipeline_version']);sample_fps=float(z['fps']) if 'fps' in z.files else None
    angles,times,confidence,sides,breaks=archive_observations(path,model.exercise)
    counter=PhaseCounter(model);timeline=[];observer_side=None
    for i,t in enumerate(times):
        changed=bool(breaks[i]) or (sides[i] is not None and observer_side is not None and sides[i]!=observer_side)
        if sides[i] is not None:observer_side=sides[i]
        row=counter.update(None if not np.isfinite(angles[i]) else float(angles[i]),float(t),identity_changed=changed)
        row.update(side=sides[i],joint_confidence=float(confidence[i]));timeline.append(row)
    valid=int(np.isfinite(angles).sum())
    return dict(exercise=model.exercise,labels=list(model.labels),count=counter.count,events=counter.events,
                count_is_estimate=True,tracking_status='unavailable' if valid==0 else 'partial' if valid/max(len(times),1)<.75 else 'observed',
                last_state=timeline[-1]['state'] if timeline else 'unknown',timeline=timeline,
                observed_frames=valid,total_frames=len(times),observed_fraction=valid/max(len(times),1),
                model_sha256=model.sha256,training_method='unsupervised_two_component_gmm',
                phase_accuracy_measured=False,count_accuracy_measured=False,
                counting_rule=[model.labels[1],model.labels[0],model.labels[1]],
                counter_version=COUNTER_VERSION,extraction_pipeline=extraction_pipeline,sample_fps=sample_fps)


def annotate_video(video,result,destination):
    import cv2
    import shutil,subprocess,os
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS)
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale=min(1,960/max(w,h));size=(int(w*scale)//2*2,int(h*scale)//2*2)
    writer=cv2.VideoWriter(str(destination),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
    if not writer.isOpened():cap.release();raise ValueError('Output video writer failed')
    timeline=result['timeline'];j=0;i=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            timestamp=i/fps;i+=1
            while j+1<len(timeline) and timeline[j+1]['timestamp_seconds']<=timestamp:j+=1
            row=timeline[j];frame=cv2.resize(frame,size)
            cv2.rectangle(frame,(0,0),(size[0],94),(25,25,25),-1)
            text=f"{result['exercise']}   {row['state']}   COUNT {row['count']}"
            cv2.putText(frame,text,(12,35),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2,cv2.LINE_AA)
            quality='tracking' if row['observation_valid'] else 'pose missing / counting withheld'
            cv2.putText(frame,quality,(12,69),cv2.FONT_HERSHEY_SIMPLEX,.52,(100,220,255),1,cv2.LINE_AA)
            writer.write(frame)
    finally:cap.release();writer.release()
    # Browser playback needs H.264; keep the intermediate only if no encoder exists.
    ffmpeg=shutil.which('ffmpeg')
    if ffmpeg:
        destination=Path(destination);temporary=destination.with_name(destination.stem+'_h264.mp4')
        kwargs={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
        completed=subprocess.run([ffmpeg,'-y','-v','error','-i',str(destination),'-an','-c:v','libx264','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)],capture_output=True,**kwargs)
        if completed.returncode==0:temporary.replace(destination)


def analyze_video(video,exercise,*,view='side',model_dir=None,output_dir=None,write_video=True):
    import uuid
    if view!='side':raise ValueError('Confirm that the video was recorded from the side')
    root=Path(__file__).parent;model=PhaseModel(Path(model_dir or root/'models')/(exercise+'.json'))
    work=Path(output_dir or root/'outputs')/uuid.uuid4().hex;work.mkdir(parents=True)
    archive=work/'pose.npz';extract_video(video,exercise,archive)
    result=count_archive(archive,model,view=view)
    result['source_video']=str(Path(video));result['pose_archive']=str(archive)
    if write_video:
        destination=work/'counted.mp4';annotate_video(video,result,destination);result['annotated_video']=str(destination)
    (work/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    result['result_file']=str(work/'result.json')
    return result
