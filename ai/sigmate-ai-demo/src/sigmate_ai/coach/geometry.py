"""Explicit dataset adapters and a shared COCO-17 coordinate/feature contract."""
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.signal import find_peaks

JOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
          "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle"]
MM2D = [0, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10]
# H36M has no eyes/ears. NaN preserves missingness instead of inventing joints.
MM3D = [9, -1, -1, -1, -1, 14, 11, 15, 12, 16, 13, 1, 4, 2, 5, 3, 6]
MEDIAPIPE = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
FEATURES = ["left_knee", "right_knee", "left_elbow", "right_elbow",
            "left_hip", "right_hip", "torso_tilt", "body_line",
            "knee_width", "elbow_width", "hip_offset"]
ANGLE_COUNT = 8

def mmfit_pose(array, dimensions=2):
    """Input D x N x (frame + joints); return frame IDs and N x 17 x D."""
    mapping = MM2D if dimensions == 2 else MM3D
    if array.ndim != 3 or array.shape[0] != dimensions:
        raise ValueError(f"Unexpected pose shape {array.shape}")
    raw = np.moveaxis(array[:, :, 1:], 0, -1)
    out = np.full((len(raw), 17, dimensions), np.nan)
    for dest, source in enumerate(mapping):
        if source >= 0:
            out[:, dest] = raw[:, source]
    return array[0, :, 0].astype(np.int64), out

def mediapipe_pose(landmarks, width=1, height=1, min_visibility=.45):
    """Image x/y use equal units (pixels), preventing aspect-ratio angle bias."""
    out = np.full((17, 2), np.nan)
    if len(landmarks) != 33:
        return out
    for dest, source in enumerate(MEDIAPIPE):
        p = landmarks[source]
        if (getattr(p, "visibility", 0) or 0) >= min_visibility:
            out[dest] = (p.x * width, p.y * height)
    return out

def fill_gaps(pose, max_gap=6):
    """Interpolate only short detector gaps; large gaps remain invalid."""
    pose = np.array(pose, dtype=float, copy=True)
    for j in range(pose.shape[1]):
        for d in range(pose.shape[2]):
            a = pose[:, j, d]
            good = np.flatnonzero(np.isfinite(a))
            if len(good) < 2:
                continue
            for l, r in zip(good[:-1], good[1:]):
                if 1 < r-l <= max_gap+1:
                    a[l:r+1] = np.linspace(a[l], a[r], r-l+1)
    return pose

def angle(a, b, c):
    u, v = a-b, c-b
    denom = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    cosine = np.sum(u*v, axis=-1) / np.maximum(denom, 1e-9)
    result = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return np.where(denom > 1e-8, result, np.nan)

def normalize(pose):
    p = np.asarray(pose, float)
    hips = (p[..., 11, :] + p[..., 12, :]) / 2
    shoulders = (p[..., 5, :] + p[..., 6, :]) / 2
    scale = np.linalg.norm(shoulders-hips, axis=-1)
    out = (p - hips[..., None, :]) / np.maximum(scale[..., None, None], 1e-6)
    # Mirror x only according to anatomical shoulders; no left/right label swap.
    sign = np.where((p[..., 5, 0] - p[..., 6, 0]) < 0, -1., 1.)
    out[..., 0] *= sign[..., None]
    return np.where((scale > 1e-6)[..., None, None], out, np.nan)

def features(pose):
    p = np.asarray(pose, float)
    values = [angle(p[...,a,:], p[...,b,:], p[...,c,:]) for a,b,c in
              [(11,13,15), (12,14,16), (5,7,9), (6,8,10),
               (5,11,13), (6,12,14)]]
    h, s, a = [(p[..., l, :] + p[..., r, :])/2 for l,r in [(11,12),(5,6),(15,16)]]
    torso = s-h
    tilt = np.degrees(np.arccos(np.clip(np.abs(torso[...,1]) /
             np.maximum(np.linalg.norm(torso,axis=-1),1e-6), 0, 1)))
    body = angle(s,h,a)
    knee_width = np.linalg.norm(p[...,13,:]-p[...,14,:],axis=-1) / np.maximum(
                 np.linalg.norm(p[...,15,:]-p[...,16,:],axis=-1), 1e-6)
    elbow_width = np.linalg.norm(p[...,7,:]-p[...,8,:],axis=-1) / np.maximum(
                  np.linalg.norm(p[...,5,:]-p[...,6,:],axis=-1), 1e-6)
    # Signed distance along gravity projected perpendicular to the body line.
    line = a-s
    t = np.sum((h-s)*line,axis=-1) / np.maximum(np.sum(line*line,axis=-1),1e-6)
    offset = (h - (s+t[...,None]*line))[...,1] / np.maximum(
             np.linalg.norm(s-h,axis=-1),1e-6)
    values += [tilt, body, knee_width, elbow_width, offset]
    return np.stack(values,axis=-1)

def primary(f, exercise):
    idx = (0,1) if exercise == "squat" else (2,3)
    a = np.asarray(f)[...,list(idx)]
    n = np.sum(np.isfinite(a), axis=-1)
    return np.divide(np.nansum(a,axis=-1), n, out=np.full(n.shape,np.nan), where=n>0)

def resample(sequence, length=48):
    s = np.asarray(sequence,float)
    flat = s.reshape(len(s),-1)
    out = np.full((length,flat.shape[1]),np.nan)
    for j in range(flat.shape[1]):
        good = np.flatnonzero(np.isfinite(flat[:,j]))
        if len(good) >= 2:
            out[:,j] = np.interp(np.linspace(0,len(s)-1,length),good,flat[good,j])
    return out.reshape((length,)+s.shape[1:])

def rep_windows(pose, exercise, prominence=12, min_seconds=.65, fps=30):
    """Extrema segmentation without using the set's annotated repetition count."""
    signal = primary(features(pose),exercise)
    good = np.flatnonzero(np.isfinite(signal))
    if len(good) < 10:
        return [], []
    smooth = gaussian_filter1d(median_filter(np.interp(np.arange(len(signal)),good,signal[good]),size=5),2)
    peaks,_ = find_peaks(-smooth,prominence=prominence,distance=max(1,int(fps*min_seconds)))
    windows = []
    for i, low in enumerate(peaks):
        lbound = 0 if i == 0 else int(peaks[i-1])
        rbound = len(smooth)-1 if i+1 == len(peaks) else int(peaks[i+1])
        start = lbound+int(np.argmax(smooth[lbound:low+1]))
        end = int(low)+int(np.argmax(smooth[low:rbound+1]))
        if end-start >= 8 and end-start <= fps*10:
            windows.append((start,end+1))
    return windows, peaks.tolist()

def dtw(a,b,band=12):
    """Banded DTW; missing channels are excluded and never filled with zero."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    n,m=len(a),len(b)
    valid=np.isfinite(a[:,None,:]) & np.isfinite(b[None,:,:])
    diff=np.where(valid,a[:,None,:]-b[None,:,:],0)
    cnt=valid.sum(-1)
    cost=np.divide((diff*diff).sum(-1),cnt,out=np.full((n,m),1e6),where=cnt>0)
    dp=np.full((n+1,m+1),np.inf);dp[0,0]=0
    prev=np.zeros((n,m),np.int8)
    for i in range(1,n+1):
        center=int(i*m/n)
        for j in range(max(1,center-band),min(m,center+band)+1):
            candidates=(dp[i-1,j-1],dp[i-1,j],dp[i,j-1])
            k=int(np.argmin(candidates));prev[i-1,j-1]=k
            dp[i,j]=cost[i-1,j-1]+candidates[k]
    i,j=n,m;path=[]
    while i and j:
        path.append((i-1,j-1));k=prev[i-1,j-1]
        if k==0:i-=1;j-=1
        elif k==1:i-=1
        else:j-=1
    path.reverse()
    return float(np.sqrt(dp[n,m]/max(len(path),1))),path

def dtw_features(pose):
    f=features(pose).copy()
    f[...,:8]/=180
    f[...,8:10]=np.clip(f[...,8:10],0,4)/4
    return np.concatenate([normalize(pose)[...,5:,:2].reshape(len(pose),-1)*.15,f],axis=-1)
