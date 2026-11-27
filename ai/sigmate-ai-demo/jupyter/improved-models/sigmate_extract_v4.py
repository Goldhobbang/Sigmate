"""Full pose model and whole-video exercise-aware actor path. Labels are not read by actor selection."""
from pathlib import Path
import os,json,time,hashlib,urllib.request
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path('/workspace/sigmate_preprocessed_v4');MODEL=Path('/workspace/pose_landmarker_full.task')

def overlap(a,b):
    inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return inter/max(1e-6,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)

def actor_path(image,world,conf,boxes,counts,exercise):
    total=len(image);score=np.full((total,3),-1e6);parent=np.zeros((total,3),int)
    unary=np.full((total,3),-1e4)
    for t in range(total):
        for k in range(int(counts[t])):
            c=conf[t,k];im=image[t,k];w=world[t,k];box=boxes[t,k]
            if not np.isfinite(w).all():continue
            core=[11,12,13,14,15,16,23,24] if exercise=='push_up' else [11,12,23,24,25,26,27,28]
            confidence=float(np.mean(c[core]));area=max(1e-5,float(np.prod(box[2:]-box[:2])))
            prior=0.
            if exercise=='push_up':
                torso=(w[11]+w[12]-w[23]-w[24])/2;vertical=abs(torso[1])/max(np.linalg.norm(torso),1e-6)
                horizontal=float(np.arccos(np.clip(vertical,0,1))/np.pi)
                wrist=(im[15,1]+im[16,1])/2;hip=(im[23,1]+im[24,1])/2
                supported=float(np.clip((wrist-hip)/max(box[3]-box[1],.05),0,1))
                prior=2.5*horizontal+supported
            unary[t,k]=confidence+.15*np.log(area)+prior
    previous=None
    for t in range(total):
        n=int(counts[t])
        if not n:continue
        if previous is None or t-previous>15:score[t,:n]=unary[t,:n]
        else:
            pn=int(counts[previous]);dt=t-previous
            for k in range(n):
                costs=[]
                for j in range(pn):
                    a=boxes[previous,j];b=boxes[t,k];dist=np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)
                    costs.append(score[previous,j]-6*dist-1.5*(1-overlap(a,b)))
                best=int(np.argmax(costs));score[t,k]=unary[t,k]+costs[best];parent[t,k]=best
        previous=t
    selected=np.full(total,-1,int)
    present=np.flatnonzero(counts)
    if len(present):
        k=int(np.argmax(score[present[-1]]))
        for i in range(len(present)-1,-1,-1):
            t=present[i];selected[t]=k
            if i and t-present[i-1]<=15:k=int(parent[t,k])
            elif i:k=int(np.argmax(score[present[i-1]]))
    return selected

def extract_video(video,exercise,out,model_path=MODEL):
    import cv2,mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(video));source_fps=cap.get(cv2.CAP_PROP_FPS)
    if source_fps<15:raise ValueError('Source FPS below 15')
    frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));n=int(np.floor((frames-1)*15/source_fps))+1
    image=np.full((n,3,33,3),np.nan,np.float32);world=image.copy();conf=np.zeros((n,3,33),np.float32)
    visibility=conf.copy();presence=conf.copy();boxes=np.full((n,3,4),np.nan,np.float32);counts=np.zeros(n,np.int16)
    opts=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model_path)),running_mode=vision.RunningMode.VIDEO,num_poses=3,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    target=0;index=0
    with vision.PoseLandmarker.create_from_options(opts) as pose:
        while True:
            ok,frame=cap.read()
            if not ok or target>=n:break
            desired=round(target*source_fps/15)
            if index>=desired:
                h,w=frame.shape[:2];ratio=min(1,960/max(h,w))
                if ratio<1:frame=cv2.resize(frame,(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA)
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB);result=pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(target*1000/15))
                candidates=[]
                for im,wo in zip(result.pose_landmarks,result.pose_world_landmarks):
                    pts=np.asarray([[p.x,p.y,p.z] for p in im],np.float32);vis=np.asarray([p.visibility for p in im]);pre=np.asarray([p.presence for p in im]);c=np.minimum(vis,pre)
                    mask=(c[11:]>=.3)
                    if mask.sum()<6:continue
                    xy=np.clip(pts[11:,:2][mask],0,1);box=np.r_[xy.min(axis=0),xy.max(axis=0)]
                    candidates.append((pts,np.asarray([[p.x,p.y,p.z] for p in wo],np.float32),vis,pre,box))
                counts[target]=len(candidates)
                for k,(im,wo,vis,pre,box) in enumerate(candidates):
                    image[target,k]=im;world[target,k]=wo;visibility[target,k]=vis;presence[target,k]=pre;conf[target,k]=np.minimum(vis,pre);boxes[target,k]=box
                target+=1
            index+=1
    cap.release();image=image[:target];world=world[:target];conf=conf[:target];visibility=visibility[:target];presence=presence[:target];boxes=boxes[:target];counts=counts[:target]
    chosen=actor_path(image,world,conf,boxes,counts,exercise);valid=chosen>=0;sel=np.maximum(chosen,0);ix=np.arange(target)
    wi=world[ix,sel];im=image[ix,sel];vis=visibility[ix,sel];pre=presence[ix,sel];box=boxes[ix,sel]
    wi[~valid]=np.nan;im[~valid]=np.nan;vis[~valid]=0;pre[~valid]=0;box[~valid]=np.nan
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,world=wi,image=im,visibility=vis,presence=pre,detected=valid,selected_boxes=box,pose_counts=counts,timestamps_ms=np.arange(target)*1000/15,fps=np.array(15.),selected_candidates=chosen)
    return dict(frames=target,detection_rate=float(valid.mean()),multi_pose_frames=int((counts>1).sum()),array_path=str(out))

def worker(row):
    out=ROOT/'landmarks'/Path(row['video']).with_suffix('.npz')
    if out.exists():return dict(row,array_path=str(out),cached=True)
    result=extract_video(Path('/workspace/Sigmate-data/Dataset Exercise Quality-wise')/row['video'],row['exercise'],out)
    return dict(row,**result,pose_version='full-exercise-actor-v4')

def main():
    ROOT.mkdir(exist_ok=True)
    if not MODEL.exists():urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',MODEL)
    rows=[json.loads(s) for s in Path('/workspace/sigmate_preprocessed_v2/manifest_quality.jsonl').read_text().splitlines()];rows=[r for r in rows if r['exercise']=='push_up']
    (ROOT/'protocol.json').write_text(json.dumps(dict(model='MediaPipe Full official Google model',model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),max_dimension=960,num_poses=3,selection='label-independent exercise prior plus Viterbi temporal continuity',original_manifest_unmodified=True),indent=2))
    completed=[];started=time.time()
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(worker,r):r for r in rows}
        for future in as_completed(futures):
            r=future.result();completed.append(r)
            (ROOT/'manifest_quality.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in completed))
            (ROOT/'status.json').write_text(json.dumps(dict(done=len(completed),total=len(rows),finished=len(completed)==len(rows),seconds=time.time()-started)))
            print('EXTRACTED',len(completed),'/',len(rows),r['video'],flush=True)
    print('V4_EXTRACTION_COMPLETE',flush=True)
if __name__=='__main__':main()
