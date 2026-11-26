"""Side pushup repetition measurements. Segmentation thresholds are signal QC, not form rules."""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter

REP_NAMES = ['elbow_bottom_deg','elbow_top_deg','elbow_range_deg',
             'shoulder_height_bottom','shoulder_travel','hip_sag_bottom',
             'hip_sag_high','hip_pike_high','body_bend_bottom_deg',
             'body_bend_high_deg','knee_bottom_deg','body_tilt_change_deg',
             'shoulder_hip_travel_difference','body_bend_change_deg']
CONTRACT = dict(fps=15, confidence=.5, maximum_interpolated_gap=3,
                minimum_peak_prominence_deg=8, minimum_peak_distance_frames=10,
                minimum_cycle_frames=8, maximum_cycle_frames=150,
                minimum_observed_cycle_fraction=.65, maximum_torso_tilt_from_horizontal_deg=65)

def _fill_short(x, maximum=3):
    x=np.asarray(x,float).copy(); good=np.isfinite(x); ids=np.flatnonzero(good)
    for a,b in zip(ids[:-1],ids[1:]):
        if 1 < b-a <= maximum+1:x[a:b+1]=np.linspace(x[a],x[b],b-a+1)
    return x

def _quant(x,q=.5):
    x=np.asarray(x); x=x[np.isfinite(x)]
    return float(np.quantile(x,q)) if len(x) else np.nan

def _angle(p,a,b,c):
    u=p[:,a]-p[:,b];v=p[:,c]-p[:,b]
    den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    out=np.degrees(np.arccos(np.clip((u*v).sum(axis=1)/np.maximum(den,1e-10),-1,1)))
    out[den<1e-8]=np.nan
    return out

def analyze_pose(path):
    with np.load(path,allow_pickle=False) as z:
        p=z['image'][:,:,:2].astype(float);conf=np.minimum(z['visibility'],z['presence'])
        detected=z['detected'].astype(bool);fps=float(z['fps']);aspect=float(z['aspect_ratio'])
        boxes=z['selected_boxes'].astype(float)
    if p.ndim!=3 or p.shape[1:]!=(33,2) or conf.shape!=p.shape[:2]:raise ValueError('Invalid pose shapes')
    if abs(fps-15)>1e-5 or not np.isfinite(aspect) or not .2<aspect<5:raise ValueError('Expected 15FPS and original aspect ratio')
    p[:,:,0]*=aspect;n=len(p)
    chains=[(11,13,15,23,25,27),(12,14,16,24,26,28)]
    choices=[]
    for s,e,w,h,k,a in chains:
        mask=detected&(conf[:,[s,e,w]]>=.5).all(axis=1)&np.isfinite(p[:,[s,e,w]]).all(axis=(1,2))
        # Reject upright background actors; do not turn rejected frames into bad-form labels.
        torso_direction=p[:,s]-p[:,h]
        torso_tilt=np.degrees(np.arctan2(abs(torso_direction[:,1]),abs(torso_direction[:,0])))
        mask &= (conf[:,h]>=.5)&np.isfinite(torso_tilt)&(torso_tilt<=65)
        upper=np.linalg.norm(p[:,s]-p[:,e],axis=1);lower=np.linalg.norm(p[:,e]-p[:,w],axis=1)
        for bone in (upper,lower):
            med=_quant(bone[mask]);mask &= (bone>max(.005,med*.25))&(bone<med*2.5)
        center=(boxes[:,:2]+boxes[:,2:])/2
        jump=np.r_[False,np.linalg.norm(np.diff(center,axis=0),axis=1)>.18]
        mask[jump]=False
        choices.append(mask)
    side=int(np.argmax([a.sum() for a in choices]));s,e,w,h,k,a=chains[side];observed=choices[side]
    def channel(value,joints):
        value=np.asarray(value,float).copy()
        valid=detected&(conf[:,joints]>=.5).all(axis=1)&np.isfinite(p[:,joints]).all(axis=(1,2))
        value[~valid]=np.nan
        return value
    elbow=channel(_angle(p,s,e,w),[s,e,w]);elbow[~observed]=np.nan
    impulse=np.r_[False,np.abs(np.diff(elbow))>65]
    observed[impulse]=False;elbow[impulse]=np.nan
    filled=_fill_short(elbow);usable=np.isfinite(filled)
    smooth=np.full(n,np.nan)
    intervals=[];edges=np.diff(np.r_[False,usable,False].astype(int))
    for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        if end-start<9:continue
        values=median_filter(filled[start:end],size=3,mode='nearest')
        values=savgol_filter(values,7,2,mode='interp');smooth[start:end]=values
        peaks,_=find_peaks(-values,prominence=8,distance=10,width=2)
        for j,bottom in enumerate(peaks):
            left=int(peaks[j-1]) if j else max(0,int(bottom)-90)
            right=int(peaks[j+1]) if j+1<len(peaks) else min(len(values)-1,int(bottom)+90)
            if bottom-left<2 or right-bottom<2:continue
            top1=left+int(np.argmax(values[left:bottom]));top2=int(bottom)+1+int(np.argmax(values[bottom+1:right+1]))
            if not 8<=top2-top1<=150:continue
            if min(values[top1],values[top2])-values[bottom]<6:continue
            begin,deep,finish=start+top1,start+int(bottom),start+top2
            coverage=float(observed[begin:finish+1].mean())
            if coverage<.65:continue
            intervals.append((begin,deep,finish,coverage))
    arm=np.linalg.norm(p[:,s]-p[:,e],axis=1)+np.linalg.norm(p[:,e]-p[:,w],axis=1)
    torso=np.linalg.norm(p[:,s]-p[:,h],axis=1)
    height=channel((p[:,w,1]-p[:,s,1])/np.maximum(arm,.02),[s,e,w])
    hipheight=channel((p[:,w,1]-p[:,h,1])/np.maximum(arm,.02),[s,e,w,h])
    dx=p[:,a,0]-p[:,s,0]
    line=p[:,s,1]+(p[:,h,0]-p[:,s,0])*(p[:,a,1]-p[:,s,1])/np.where(abs(dx)>.03,dx,np.nan)
    sag=channel((p[:,h,1]-line)/np.maximum(torso,.02),[s,h,a])
    bend=channel(180-_angle(p,s,h,a),[s,h,a]);knee=channel(_angle(p,h,k,a),[h,k,a])
    direction=p[:,s]-p[:,h]
    tilt=channel(np.degrees(np.arctan2(abs(direction[:,1]),abs(direction[:,0]))),[s,h])
    vectors=[];reps=[]
    for begin,deep,finish,coverage in intervals:
        bottom=np.arange(max(begin,deep-2),min(finish,deep+2)+1)
        top=np.unique(np.r_[np.arange(begin,min(deep,begin+3)),np.arange(max(deep+1,finish-2),finish+1)])
        whole=np.arange(begin,finish+1)
        height_bottom=_quant(height[bottom]);height_top=_quant(height[top])
        hip_bottom=_quant(hipheight[bottom]);hip_top=_quant(hipheight[top])
        vector=[_quant(smooth[bottom]),_quant(smooth[top],.8),
                _quant(smooth[top],.8)-_quant(smooth[bottom]),height_bottom,height_top-height_bottom,
                _quant(sag[bottom]),_quant(sag[whole],.9),-_quant(sag[whole],.1),
                _quant(bend[bottom]),_quant(bend[whole],.9),_quant(knee[bottom]),
                abs(_quant(tilt[top])-_quant(tilt[bottom])),
                (height_top-height_bottom)-(hip_top-hip_bottom),
                _quant(bend[bottom])-_quant(bend[top])]
        vector=np.asarray(vector,np.float32);vector[~np.isfinite(vector)]=np.nan
        vectors.append(vector)
        reps.append(dict(index=len(reps)+1,start_frame=int(begin),bottom_frame=int(deep),end_frame=int(finish),
                         start_seconds=begin/15,bottom_seconds=deep/15,end_seconds=finish/15,
                         observed_fraction=coverage,alignment_measured=bool(np.isfinite(vector[5]) and np.isfinite(vector[8])),
                         measurements={k:None if not np.isfinite(v) else float(v) for k,v in zip(REP_NAMES,vector)}))
    matrix=np.stack(vectors) if vectors else np.empty((0,len(REP_NAMES)),np.float32)
    covered=np.zeros(n,bool)
    for b,_,f,_ in intervals:covered[b:f+1]=True
    return matrix,dict(repetitions=reps,feature_names=REP_NAMES,dominant_side=['left','right'][side],
                       source_frames=n,observed_core_frames=int(observed.sum()),observed_core_fraction=float(observed.mean()) if n else 0.,
                       repetition_coverage=float(covered.mean()) if n else 0.,
                       alignment_measured_reps=sum(r['alignment_measured'] for r in reps),
                       rep_labels_available=False,segmentation_is_estimated=True)
