"""Run from a Jupyter subprocess cell; original videos are read-only inputs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json
import numpy as np
from phase_video import extract_video,sha256,PIPELINE_VERSION,POSE_SHA256


def prepare_one(job):
    video,exercise,destination=job
    if destination.exists():
        try:
            with np.load(destination,allow_pickle=False) as z:
                if str(z['pipeline_version'])==PIPELINE_VERSION and str(z['pose_model_sha256'])==POSE_SHA256 and str(z['source_video_sha256'])==sha256(video):return str(destination)
        except (ValueError,OSError,KeyError):pass
    extract_video(video,exercise,destination)
    return str(destination)


def run(data,cache,output,workers=2):
    from train_phase_models import train
    jobs=[]
    for exercise in ('squat','push_up'):
        videos=sorted((data/exercise).glob('*/side/*.mp4'))
        if not videos:raise ValueError('No side-view videos found for '+exercise)
        jobs.extend((video,exercise,cache/exercise/(video.stem+'.npz')) for video in videos)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(prepare_one,job):job for job in jobs}
        for index,future in enumerate(as_completed(futures),1):
            print('POSE_READY',index,'/',len(jobs),future.result(),flush=True)
    train(cache,output)
    print('PHASE_TRAINING_COMPLETE',str(output),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--cache',type=Path,required=True);parser.add_argument('--output',type=Path,default=Path(__file__).parent/'models');parser.add_argument('--workers',type=int,default=2)
    a=parser.parse_args();run(a.data,a.cache,a.output,a.workers)
