import numpy as np
from sigmate_pose_features_v3 import features as phase_features

def features(path,exercise,windows=None):
    with np.load(path,allow_pickle=False) as z:
        c=np.minimum(z['visibility'],z['presence']);det=z['detected'].astype(bool);w=z['world'];n=len(w)
    chains=[[11,13,15,23],[12,14,16,24]] if exercise=='push_up' else [[11,23,25,27],[12,24,26,28]]
    masks=[det&(c[:,js]>=.5).all(axis=1)&np.isfinite(w[:,js]).all(axis=(1,2)) for js in chains]
    side=int(np.argmax([m.sum() for m in masks]));mask=masks[side]
    if mask.sum()<29:raise ValueError('Fewer than 29 reliable core frames')
    windows=[dict(start_frame=0,end_frame_exclusive=n,valid_frame_mask=mask.tolist(),preferred_side=['left','right'][side])]
    return phase_features(path,exercise,windows)
