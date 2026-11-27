import numpy as np
import math
def normalize_world(sequence):
    data=np.asarray(sequence,dtype=np.float64).copy()
    hip=(data[:,23,:]+data[:,24,:])/2.0
    data-=hip[:,None,:]
    shoulder=(data[:,11,:]+data[:,12,:])/2.0
    hip_after=(data[:,23,:]+data[:,24,:])/2.0
    scale=np.maximum(np.linalg.norm(shoulder-hip_after,axis=1),1e-6)
    return data/scale[:,None,None]
def angle(w,indices,confidence):
    a,b,c=indices;u=w[:,a]-w[:,b];v=w[:,c]-w[:,b];den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    value=np.arccos(np.clip((u*v).sum(axis=1)/np.maximum(den,1e-8),-1,1))/np.pi
    value[(confidence[:,indices]<.5).any(axis=1)|(den<1e-8)]=np.nan;return value

def make_features(array_path,windows,exercise):
    if exercise not in ('push_up','squat'):raise ValueError('Unsupported exercise')
    with np.load(array_path,allow_pickle=False) as z:
        world=z['world'];confidence=np.minimum(z['visibility'],z['presence']);fps=float(z['fps'])
    if world.ndim!=3 or world.shape[1:]!=(33,3) or abs(fps-15)>1e-4:raise ValueError('Expected 15FPS MediaPipe33 world coordinates')
    selected={}
    for r in windows:
        start,end=int(r['start_frame']),int(r['end_frame_exclusive']);mask=np.asarray(r['valid_frame_mask'],dtype=bool)
        if not 0<=start<end<=len(world) or len(mask)!=end-start:raise ValueError('Invalid window range')
        for i in np.arange(start,end)[mask]:
            side=r['preferred_side'];j=[11,13,15,23] if side=='left' else [12,14,16,24]
            if exercise=='squat':j=[11,23,25,27] if side=='left' else [12,24,26,28]
            score=float(np.nanmean(confidence[i,j]))
            if i not in selected or score>selected[i][0]:selected[int(i)]=(score,side)
    indexes=np.array(sorted(selected),dtype=int)
    if len(indexes)<29:raise ValueError('Insufficient reliable movement frames')
    w=world[indexes].copy();conf=confidence[indexes];norm=normalize_world(w)
    if not np.isfinite(norm).all():raise ValueError('Non-finite accepted pose')
    sides=[selected[int(i)][1] for i in indexes];joint=[];channels=[]
    for n,side in enumerate(sides):
        js=([11,13,15,23] if side=='left' else [12,14,16,24]) if exercise=='push_up' else ([11,23,25,27] if side=='left' else [12,24,26,28])
        pts=norm[n,js].copy()
        if side=='right':pts[:,0]*=-1
        joint.append(pts)
    joint=np.clip(np.asarray(joint),-10,10)
    names=[f'joint{j}_{axis}' for j in range(4) for axis in ('x','y','z')]
    channels=[joint.reshape(len(indexes),12)]
    for a in range(4):
        for b in range(a+1,4):channels.append(np.linalg.norm(joint[:,a]-joint[:,b],axis=1)[:,None]);names.append(f'distance_{a}_{b}')
    for ai,(a,b,c) in enumerate([(0,1,2),(1,2,3)] if exercise=='squat' else [(0,1,2),(1,0,3)]):
        u=joint[:,a]-joint[:,b];v=joint[:,c]-joint[:,b];den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        channels.append((np.arccos(np.clip((u*v).sum(axis=1)/np.maximum(den,1e-8),-1,1))/np.pi)[:,None]);names.append('primary_angle_'+str(ai))
    body=[];knee=[];ankle=[];torso=[]
    for n,side in enumerate(sides):
        shoulder,hip,kn,an,toe=(11,23,25,27,31) if side=='left' else (12,24,26,28,32)
        body.append(angle(w[n:n+1],(shoulder,hip,an),conf[n:n+1])[0]);knee.append(angle(w[n:n+1],(hip,kn,an),conf[n:n+1])[0]);ankle.append(angle(w[n:n+1],(kn,an,toe),conf[n:n+1])[0])
        v=w[n,shoulder]-w[n,hip];length=np.linalg.norm(v);value=math.acos(np.clip(abs(v[1])/max(length,1e-8),-1,1))/np.pi
        torso.append(value if min(conf[n,shoulder],conf[n,hip])>=.5 and length>1e-8 else np.nan)
    for name,value in [('body_line',body),('knee_angle',knee),('ankle_angle',ankle),('torso_inclination',torso)]:channels.append(np.asarray(value)[:,None]);names.append(name)
    for name,pair,base in [('knee_ankle_width',(25,26),(27,28)),('knee_hip_width',(25,26),(23,24))]:
        value=np.linalg.norm(w[:,pair[0]]-w[:,pair[1]],axis=1)/np.maximum(np.linalg.norm(w[:,base[0]]-w[:,base[1]],axis=1),1e-5)
        value[(conf[:,list(pair+base)]<.5).any(axis=1)]=np.nan;channels.append(np.clip(value,0,10)[:,None]);names.append(name)
    values=np.concatenate(channels,axis=1);features=[];feature_names=[]
    for c,name in enumerate(names):
        x=values[:,c];finite=np.isfinite(x);v=x[finite]
        stats=[np.nan]*9
        if len(v):
            quant=np.quantile(v,[.05,.25,.5,.75,.95]);stats=list(quant)+[float(v.mean()),float(v.std()),float(quant[-1]-quant[0])]
            adjacent=finite[:-1]&finite[1:]&(np.diff(indexes)==1)
            speed=np.abs(np.diff(x)[adjacent])*15;stats.append(float(np.quantile(speed,.9)) if len(speed) else np.nan)
        features.extend(stats);feature_names.extend(name+'_'+s for s in ('q05','q25','q50','q75','q95','mean','std','span','speed90'))
    return np.asarray(features,dtype=np.float32),feature_names,dict(reliable_frames=len(indexes),windows=len(windows),source_frames=len(world))