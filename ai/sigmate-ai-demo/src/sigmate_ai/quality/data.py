"""Mendeley raw video -> quality-audited 17-joint repetition records."""
import argparse,json,re,time,subprocess
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
from sigmate_ai.coach.geometry import MEDIAPIPE,rep_windows,fill_gaps,resample,dtw_features
from sigmate_ai.coach.reference import save_json

ROOT=Path('/workspace/training')
def guard():
    stamp=(ROOT/'logs/mendeley/start-utc.txt').read_text().strip()
    if time.time()-datetime.fromisoformat(stamp).timestamp()>=21600:
        raise TimeoutError('six-hour total budget reached')
    used=int(subprocess.check_output(['du','-sk',str(ROOT)],text=True).split()[0])*1024
    if used>=15_000_000_000:raise RuntimeError('15 GB disk cap')
    return used
def parse_name(name):
    m=re.fullmatch(r'subject_(\d+)_(push_up|squat)_(good|bad)_(front|side|diagonal)\.mp4',name,re.I)
    if not m:raise ValueError('unrecognized naming contract: '+name)
    subject,exercise,quality,view=m.groups()
    return dict(subject=int(subject),exercise=exercise.lower(),label=int(quality.lower()=='bad'),original_label=quality.lower(),view=view.lower())
def extract(root=ROOT/'data/mendeley',fps=12):
    import mediapipe as mp
    from sigmate_ai.model_asset import ensure_model
    from sigmate_ai.pose_session import make_landmarker,load_runtime
    model=ensure_model();runtime=load_runtime()
    cache=root/'poses';cache.mkdir(parents=True,exist_ok=True)
    output=root/'reps';output.mkdir(parents=True,exist_ok=True)
    audit=[];rep_rows=[]
    videos=sorted((root/'videos').glob('*.mp4'))
    for clip_index,path in enumerate(videos):
        if clip_index%15==0:guard()
        meta=parse_name(path.name);pose_file=cache/(path.stem+'.npz')
        if pose_file.exists():
            with np.load(pose_file,allow_pickle=False) as data:
                poses=data['poses'];confidence=data['confidence'];times=data['times']
        else:
            cap=cv2.VideoCapture(str(path))
            source_fps=float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(source_fps) or source_fps<=0:source_fps=30
            stride=max(1,round(source_fps/fps));points=[];vis=[];times=[];index=0
            detector=make_landmarker(model,runtime,mp.tasks.vision.RunningMode.VIDEO)
            try:
                while True:
                    ok,frame=cap.read()
                    if not ok:break
                    if index/source_fps>120:break
                    if index%stride==0:
                        height,width=frame.shape[:2]
                        if max(height,width)>960:
                            scale=960/max(height,width)
                            frame=cv2.resize(frame,(round(width*scale),round(height*scale)))
                        rgb=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                        result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(index/source_fps*1000))
                        p=np.full((17,2),np.nan,np.float32);c=np.zeros(17,np.float32)
                        if result.pose_landmarks:
                            lms=result.pose_landmarks[0]
                            for j,k in enumerate(MEDIAPIPE):
                                lm=lms[k];c[j]=float(lm.visibility or 0)
                                if c[j]>=.45:p[j]=[lm.x*frame.shape[1],lm.y*frame.shape[0]]
                        points.append(p);vis.append(c);times.append(index/source_fps)
                    index+=1
            finally:
                cap.release();detector.close()
            poses=np.asarray(points);confidence=np.asarray(vis);times=np.asarray(times)
            np.savez_compressed(pose_file,poses=poses,confidence=confidence,times=times)
        if len(poses)==0:
            audit.append(dict(file=path.name,**meta,status='excluded',reason='decode_no_frames'));continue
        good=(confidence[:,5:].mean(1)>=.55)
        good &= np.isfinite(poses[:,[5,6,11,12]]).all(axis=(1,2))
        ratio=float(good.mean())
        entry=dict(file=path.name,**meta,sampled_frames=len(poses),reliable_frames=int(good.sum()),
                   reliable_fraction=ratio,
                   effective_sample_fps=float(1/np.median(np.diff(times))) if len(times)>1 else None,
                   segmentation_nominal_fps=fps)
        if good.sum()<20 or ratio<.35:
            audit.append(dict(entry,status='excluded',reason='too_few_reliable_frames'));continue
        p=fill_gaps(poses[good],max_gap=6)
        windows,peaks=rep_windows(p,meta['exercise'],prominence=12,min_seconds=.55,fps=fps)
        if not windows:
            audit.append(dict(entry,status='excluded',reason='no_complete_repetition_extrema'));continue
        accepted=0
        for rep_index,(a,b) in enumerate(windows):
            sequence=p[a:b]
            if len(sequence)<8:continue
            x=dtw_features(resample(sequence,48)).astype(np.float32)
            if np.isfinite(x).mean()<.65:continue
            filename=f'{path.stem}_rep{rep_index:03d}.npz'
            np.savez_compressed(output/filename,x=x,pose=resample(sequence,48).astype(np.float32))
            rep_rows.append(dict(meta,file=filename,clip=path.name,rep_index=rep_index,
                                 source_start_sec=float(times[good][a]),source_end_sec=float(times[good][b-1])))
            accepted+=1
        audit.append(dict(entry,status='accepted' if accepted else 'excluded',
                          reason='ok' if accepted else 'no_reliable_rep_features',reps=accepted))
        if clip_index%10==0:
            save_json(root/'clip-audit.json',audit);save_json(root/'repetitions.json',rep_rows)
            print('processed',clip_index+1,'/',len(videos),'reps',len(rep_rows),flush=True)
    save_json(root/'clip-audit.json',audit);save_json(root/'repetitions.json',rep_rows)
    summary={'downloaded_clips':len(videos),'accepted_clips':sum(a['status']=='accepted' for a in audit),
             'excluded_clips':sum(a['status']=='excluded' for a in audit),'repetitions':len(rep_rows),
             'disk_bytes':guard(),'extractor':'MediaPipe Pose Landmarker lite, 33 landmarks -> shared 17',
             'app_detector_note':'ML Kit Pose and MediaPipe Pose use compatible 33-point anatomy; detector weights/backend are not identical'}
    save_json(ROOT/'Sigmate/docs/training/mendeley-data-audit.json',{'summary':summary,'clips':audit})
    print(json.dumps(summary),flush=True)
if __name__=='__main__':extract()
