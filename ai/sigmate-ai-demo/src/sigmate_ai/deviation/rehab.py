"""Stream one REHAB clip, cache MP33->17 once, remove decoded video immediately."""
import csv,json,zipfile,shutil,time
from pathlib import Path
import cv2,numpy as np
from sigmate_ai.coach.geometry import MEDIAPIPE
from sigmate_ai.coach.reference import save_json
ROOT=Path('/workspace/training')
def main():
 import mediapipe as mp
 from sigmate_ai.model_asset import ensure_model
 from sigmate_ai.pose_session import make_landmarker,load_runtime
 root=ROOT/'data/rehab';cache=root/'poses';cache.mkdir(exist_ok=True)
 rows=[r for r in csv.DictReader((root/'Segmentation.csv').open(),delimiter=';') if r['exercise_id'] in ['3','6']]
 ids={r['video_id'] for r in rows}
 while not (root/'videos.zip.manifest.json').exists():time.sleep(10)
 audit=[]
 with zipfile.ZipFile(root/'videos.zip') as z:
  members=[i for i in z.infolist() if i.filename.endswith('.mp4') and any(x in i.filename for x in ids)]
  for n,item in enumerate(members):
   name=Path(item.filename).stem;out=cache/(name+'.npz')
   if not out.exists():
    video=root/'current.mp4'
    try:
     with z.open(item) as inp,video.open('wb') as dst:shutil.copyfileobj(inp,dst)
     cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS) or 30
     detector=make_landmarker(ensure_model(),load_runtime(),mp.tasks.vision.RunningMode.VIDEO)
     poses=[];visibility=[];frames=[];idx=0
     try:
      while True:
       ok,frame=cap.read()
       if not ok:break
       if idx%3==0:
        h,w=frame.shape[:2]
        if max(h,w)>960:frame=cv2.resize(frame,(round(w*960/max(h,w)),round(h*960/max(h,w))))
        result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))),round(idx*1000/fps))
        p=np.full((17,2),np.nan,np.float32);v=np.zeros(17,np.float32)
        if result.pose_landmarks:
         for j,k in enumerate(MEDIAPIPE):
          lm=result.pose_landmarks[0][k];v[j]=lm.visibility or 0
          if v[j]>=.45:p[j]=[lm.x*frame.shape[1],lm.y*frame.shape[0]]
        poses.append(p);visibility.append(v);frames.append(idx)
       idx+=1
     finally:cap.release();detector.close()
     np.savez_compressed(out,poses=poses,confidence=visibility,frames=frames)
    finally:
     if video.exists():video.unlink()
   audit.append({'member':item.filename,'cache':out.name})
   save_json(root/'video-cache-audit.json',audit)
   print(n+1,'/',len(members),name,flush=True)
 (root/'videos.zip').unlink()
 # 120fps copies are not used by the 30fps annotation.
 for f in root.rglob('*120fps.npy'):f.unlink()
 save_json(root/'extraction-complete.json',{'clips':len(audit),'raw_videos_retained':False})
if __name__=='__main__':main()
