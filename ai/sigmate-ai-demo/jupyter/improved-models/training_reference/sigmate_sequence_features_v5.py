"""Anatomical and phase-conditioned features; no identity, view, filename or label input."""
import numpy as np
from sigmate_pose_features_v2 import make_features as old_features

def sequence(path, exercise):
    with np.load(path,allow_pickle=False) as z:
        w=z['world'].astype(float);im=z['image'].astype(float);c=np.minimum(z['visibility'],z['presence']);det=z['detected'].astype(bool)
        fps=float(z['fps'])
    if abs(fps-15)>1e-4:raise ValueError('Expected 15 FPS')
    chains=[[11,13,15,23],[12,14,16,24]] if exercise=='push_up' else [[11,23,25,27],[12,24,26,28]]
    scores=[np.mean((c[:,j]>=.5).all(axis=1)&det) for j in chains];side=int(np.argmax(scores))
    core=chains[side];valid=det&(c[:,core]>=.5).all(axis=1)&np.isfinite(w[:,core]).all(axis=(1,2))
    # Do not remove shallow repetitions by requiring a minimum motion range.
    idx=np.flatnonzero(valid)
    if len(idx)<29:raise ValueError('Insufficient core pose observations')
    w=w[idx];im=im[idx];c=c[idx]
    shoulder=(w[:,11]+w[:,12])/2;hip=(w[:,23]+w[:,24])/2
    scale=np.maximum(np.linalg.norm(shoulder-hip,axis=1),1e-5)
    channels={}
    def add(name,x,joints):
        x=np.asarray(x,float).copy();x[(c[:,joints]<.5).any(axis=1)]=np.nan
        x[~np.isfinite(x)]=np.nan;channels[name]=np.clip(x,-10,10)
    def angle(points,a,b,d):
        u=points[:,a]-points[:,b];v=points[:,d]-points[:,b];den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        return np.arccos(np.clip((u*v).sum(axis=1)/np.maximum(den,1e-8),-1,1))/np.pi
    sides=[(11,13,15,23,25,27,29,31),(12,14,16,24,26,28,30,32)]
    primary=[]
    for k,(s,e,r,h,n,a,heel,toe) in enumerate(sides):
        tag='near' if k==side else 'far'
        for space,points in [('world',w),('image',im[:,:,:2])]:
            for name,j in [('elbow',(s,e,r)),('shoulder',(e,s,h)),('hip',(s,h,n)),('body',(s,h,a)),('knee',(h,n,a)),('ankle',(n,a,toe))]:
                add(f'{space}_{tag}_{name}',angle(points,*j),list(j))
            torso=points[:,s]-points[:,h];den=np.linalg.norm(torso,axis=1)
            add(f'{space}_{tag}_inclination',np.arccos(np.clip(-torso[:,1]/np.maximum(den,1e-6),-1,1))/np.pi,[s,h])
        for name,(j1,j2) in [('wrist_shoulder',(r,s)),('wrist_hip',(r,h)),('hip_ankle',(h,a)),('shoulder_ankle',(s,a)),('knee_toe',(n,toe))]:
            add(f'world_{tag}_{name}',np.linalg.norm(w[:,j1]-w[:,j2],axis=1)/scale,[j1,j2,11,12,23,24])
        add(f'world_{tag}_hip_height',(w[:,a,1]-w[:,h,1])/scale,[a,h,11,12,23,24])
        primary.append(channels[f'world_{tag}_'+('elbow' if exercise=='push_up' else 'knee')])
    for name,pair,base in [('knee_ankle',(25,26),(27,28)),('knee_hip',(25,26),(23,24)),('wrist_shoulder',(15,16),(11,12)),('elbow_shoulder',(13,14),(11,12))]:
        for space,points in [('world',w),('image',im[:,:,:2])]:
            add(space+'_'+name+'_width',np.linalg.norm(points[:,pair[0]]-points[:,pair[1]],axis=1)/np.maximum(np.linalg.norm(points[:,base[0]]-points[:,base[1]],axis=1),1e-5),list(pair+base))
    for space in ('world','image'):
        for name in ('elbow','shoulder','hip','body','knee','ankle','inclination'):
            add(space+'_asymmetry_'+name,np.abs(channels[f'{space}_near_{name}']-channels[f'{space}_far_{name}']),[])
    return np.column_stack([channels[k] for k in sorted(channels)]),idx,sorted(channels)
