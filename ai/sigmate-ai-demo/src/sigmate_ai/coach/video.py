"""Video/camera input with reference overlays and durable per-rep session reports."""
import csv
import json
import os
from pathlib import Path
import time
import cv2
import numpy as np
from .geometry import mediapipe_pose, MEDIAPIPE, JOINTS
from .reference import LiveCoach, load_reference, save_json

EDGES=[(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
       (11,13),(13,15),(12,14),(14,16)]

def add_arguments(parser, demo_root):
    parser.add_argument("--source",type=Path,help="Video file, instead of a webcam")
    parser.add_argument("--headless",action="store_true")
    parser.add_argument("--output-dir",type=Path,default=None,help="New session directory")
    parser.add_argument("--reference-dir",type=Path,default=demo_root/"artifacts"/"mmfit")
    parser.add_argument("--max-frames",type=int,default=None)
    parser.add_argument("--max-seconds",type=float,default=600)
    parser.add_argument("--font",type=Path,help="Korean TTF/TTC font for saved overlay")
    parser.add_argument("--quality-model",type=Path,default=demo_root/"artifacts"/"quality"/"quality-bundle.json")
    parser.add_argument("--experimental-view-templates",action="store_true",
        help="Opt into view templates; current synthetic-cue regression is worse than MM-Fit baseline")
    parser.add_argument("--no-quality",action="store_true",help="MM-Fit baseline without classifier/view templates")
    parser.add_argument("--pose-replay",type=Path,help="MM-Fit/synthetic Nx17x2 replay for deterministic E2E")

def draw_skeleton(frame,pose,highlight=()):
    highlighted=set(highlight)
    for a,b in EDGES:
        if np.isfinite(pose[[a,b]]).all():
            pts=[tuple(np.rint(pose[j]).astype(int)) for j in (a,b)]
            cv2.line(frame,*pts,(35,160,70),2,cv2.LINE_AA)
    for j,p in enumerate(pose):
        if np.isfinite(p).all():
            cv2.circle(frame,tuple(np.rint(p).astype(int)),6 if j in highlighted else 3,
                       (30,30,235) if j in highlighted else (35,160,70),-1,cv2.LINE_AA)

class SessionWriter:
    def __init__(self,root,fps,size,exercise,source,mode):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False)
        self.path=self.root/"overlay.mp4"
        self.video=cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*"mp4v"),fps,size)
        if not self.video.isOpened():raise OSError(f"Cannot write {self.path}")
        self.frame_file=(self.root/"frames.jsonl").open("w",encoding="utf-8")
        self.meta={"exercise":exercise,"source":str(source),"input_mode":mode,"fps":fps,
                   "image_size":size,"status":"running","frames":0,"repetitions":0}
        self.events=[];self.started=time.perf_counter();self.closed=False
        self._reports()

    def _reports(self):
        save_json(self.root/"summary.json",dict(self.meta,reps=self.events,
            elapsed_seconds=time.perf_counter()-self.started))
        with (self.root/"repetitions.csv").open("w",newline="",encoding="utf-8-sig") as f:
            fields=["rep","start_frame","end_frame","dtw_distance","error_types","joints","cues"]
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for e in self.events:
                writer.writerow({k:e.get(k) for k in fields[:4]}|{
                    "error_types":";".join(x["type"] for x in e["errors"]),
                    "joints":";".join(sorted({j for x in e["errors"] for j in x["joints"]})),
                    "cues":";".join(x["cue"] for x in e["errors"])})

    def write(self,frame,result,index,source_ms):
        self.video.write(frame)
        self.meta["frames"]+=1;self.meta["repetitions"]=result["count"]
        self.frame_file.write(json.dumps({"frame":index,"source_ms":source_ms,**result},
                                        ensure_ascii=False,allow_nan=False)+"\n")
        if result["summary"] is not None:
            self.events.append(result["summary"]);self._reports()
        if index%120==0:self.frame_file.flush()

    def close(self,status="completed"):
        if self.closed:return
        self.closed=True;self.video.release();self.frame_file.close()
        self.meta["status"]=status
        self.meta["processing_fps"]=self.meta["frames"]/max(time.perf_counter()-self.started,1e-6)
        self._reports()

def run(args):
    from sigmate_ai.model_asset import ensure_model
    from sigmate_ai.pose_session import make_landmarker,load_runtime
    from sigmate_ai.drawing import draw_status,font_warning,content_rect
    import mediapipe as mp
    ref_path=args.reference_dir/f"{args.exercise}.json"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Train/export MM-Fit reference first: {ref_path}")
    ref=load_reference(ref_path)
    if args.font:os.environ["SIGMATE_FONT"]=str(args.font)
    source=str(args.source) if args.source else args.camera
    capture=cv2.VideoCapture(source)
    if not capture.isOpened():raise OSError(f"Cannot open source: {source}")
    fps=float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or not 1<=fps<=240:fps=30.
    replay=None;landmarker=None;writer=None;status="failed"
    predictor=None;view_references={}
    if not args.no_quality and args.quality_model.is_file():
        from sigmate_ai.quality.inference import QualityPredictor,VIEWS
        predictor=QualityPredictor(args.quality_model)
        for view in VIEWS:
            file=args.quality_model.parent/f"reference-{args.exercise}-{view}.json"
            if file.is_file():view_references[view]=load_reference(file)
    options=dict(ref.get("counter",{}))
    if predictor is not None:options["min_range"]=predictor.bundle.get("counter_min_range",18)
    coach=LiveCoach(ref,fps=fps,counter_options=options,
                    quality_predictor=predictor,view_references=view_references,use_view_templates=args.experimental_view_templates)
    try:
        if args.pose_replay:
            if not args.source:raise ValueError("--pose-replay requires --source video")
            with np.load(args.pose_replay,allow_pickle=False) as data:
                replay=np.array(data["poses"])
            if replay.ndim!=3 or replay.shape[1:]!=(17,2):raise ValueError("Replay must be Nx17x2 pixels")
        else:
            runtime=load_runtime()
            landmarker=make_landmarker(ensure_model(),runtime,mp.tasks.vision.RunningMode.VIDEO)
        warning=font_warning()
        if warning:print(warning,flush=True)
        root=args.output_dir or Path("sessions")/time.strftime("%Y%m%d-%H%M%S")
        previous=-1;index=0;tick=time.perf_counter()
        while True:
            if args.max_frames is not None and index>=args.max_frames:break
            if time.perf_counter()-tick>=args.max_seconds:status="time_limit";break
            ok,frame=capture.read()
            if not ok:break
            height,width=frame.shape[:2]
            if writer is None:
                writer=SessionWriter(root,fps,(width,height),args.exercise,source,
                                     "pose_replay" if replay is not None else "mediapipe")
            source_ms=index*1000/fps if args.source else (time.perf_counter()-tick)*1000
            timestamp=max(previous+1,int(source_ms));previous=timestamp
            if replay is not None:
                if index>=len(replay):break
                pose=replay[index]
            else:
                rgb=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                prediction=landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),timestamp)
                poses=prediction.pose_landmarks or []
                pose=mediapipe_pose(poses[0] if poses else [],width,height)
            region=content_rect(frame)
            result=coach.update(pose)
            draw_skeleton(frame,pose,result["joints"])
            display_fps=(index+1)/max(time.perf_counter()-tick,1e-6)
            lines=[f'운동 {args.exercise}  DTW 모범 대조',
                   f'반복 {result["count"]}  구간 {result["phase"]}  FPS {display_fps:.1f}']
            lines+=result["cues"] or (["관절 검출을 기다립니다."] if not result["stable"] else ["동작을 이어가세요."])
            q=result.get("quality")
            if q and q.get("available",True):
                lines.append(f'최근 회차 good {q["good_probability"]:.0%} / bad {q["bad_probability"]:.0%} / {q["view"]}')
            draw_status(frame,lines,region)
            writer.write(frame,result,index,source_ms);index+=1
            if not args.headless:
                cv2.imshow("Sigmate reference coach",frame)
                key=cv2.waitKey(1)&0xff
                if key in (27,ord("q")):break
                if key==ord("r"):raise ValueError("Start a new session to reset the saved count")
            if index%300==0 and Path("/workspace/training").is_dir():
                import subprocess
                used=int(subprocess.check_output(["du","-sk","/workspace/training"],text=True).split()[0])*1024
                if used>=14_500_000_000:status="disk_limit";break
        if status=="failed":status="completed"
        if writer is None:raise ValueError("Source contains no readable frames")
        print(f"SESSION {writer.root} frames={index} reps={coach.counter.count}",flush=True)
        return 0
    except KeyboardInterrupt:
        status="interrupted";return 0
    finally:
        capture.release()
        if landmarker is not None:landmarker.close()
        if writer is not None:writer.close(status)
        if not args.headless:cv2.destroyAllWindows()
