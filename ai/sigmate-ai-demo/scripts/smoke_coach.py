"""Render held-out MM-Fit pose clips for reproducible, labelled E2E smoke checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from sigmate_ai.coach.train import load_sets
from sigmate_ai.coach.video import draw_skeleton

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("/workspace/training"))
    a=p.parse_args();out=a.root/"sessions"/time.strftime("smoke-%Y%m%d-%H%M%S");out.mkdir(parents=True,exist_ok=False)
    sets,_=load_sets(a.root/"data/mmfit")
    demo=Path(__file__).resolve().parents[1]
    reports=[]
    for exercise in ["squat","push_up"]:
        s=next(s for s in sets if s["split"]=="test" and s["exercise"]==exercise)
        pose=s["pose"].copy()
        low=np.nanmin(pose.reshape(-1,2),axis=0);high=np.nanmax(pose.reshape(-1,2),axis=0)
        factor=min(540/(high[0]-low[0]),360/(high[1]-low[1]))
        pose=(pose-(low+high)/2)*factor+[320,260]
        source=out/f"{exercise}-input.mp4";replay=out/f"{exercise}-poses.npz"
        np.savez_compressed(replay,poses=pose)
        writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"mp4v"),30,(640,480))
        if not writer.isOpened():raise RuntimeError("input video writer failed")
        for frame in pose:
            image=np.full((480,640,3),240,np.uint8);draw_skeleton(image,frame)
            writer.write(image)
        writer.release()
        dest=out/f"{exercise}-replay-e2e"
        command=[sys.executable,str(demo/"webcam_demo.py"),"--exercise",exercise,
                 "--source",str(source),"--pose-replay",str(replay),"--headless",
                 "--font",str(a.root/"cache/fonts/NotoSansKR.ttf"),"--output-dir",str(dest)]
        subprocess.run(command,check=True,timeout=1200)
        summary=json.loads((dest/"summary.json").read_text())
        capture=cv2.VideoCapture(str(dest/"overlay.mp4"))
        n=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));capture.release()
        assert n==summary["frames"]==len(pose),(n,summary["frames"],len(pose))
        assert len(summary["reps"])==summary["repetitions"]
        assert (dest/"repetitions.csv").stat().st_size>50
        reports.append({"exercise":exercise,"mode":"MM-Fit pose replay; not camera pose accuracy",
                        "expected_reps":s["expected"],"count":summary["repetitions"],
                        "frames":n,"processing_fps":summary["processing_fps"],
                        "session":str(dest),"workout":s["workout"],"subject":s["subject"]})
    # Exercise the real MediaPipe path on the rendered skeleton clip. This checks
    # decode/inference/no-detection/report plumbing, not real-human pose accuracy.
    dest=out/"mediapipe-source-smoke"
    subprocess.run([sys.executable,str(demo/"webcam_demo.py"),"--source",str(source),
                    "--exercise","push_up","--headless","--max-frames","90",
                    "--font",str(a.root/"cache/fonts/NotoSansKR.ttf"),
                    "--output-dir",str(dest)],check=True,timeout=1200)
    summary=json.loads((dest/"summary.json").read_text())
    assert summary["input_mode"]=="mediapipe" and summary["frames"]==90
    reports.append({"mode":"MediaPipe on rendered skeleton (plumbing only)",
                    "frames":summary["frames"],"processing_fps":summary["processing_fps"],
                    "repetitions":summary["repetitions"]})
    doc=a.root/"Sigmate/docs/training/e2e-metrics.json"
    doc.write_text(json.dumps(reports,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(reports,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
