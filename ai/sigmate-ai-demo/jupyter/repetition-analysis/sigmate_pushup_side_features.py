"""Side-view pushup kinematics. No filename, identity, label or camera position inputs."""
import numpy as np

def make_features(path):
    with np.load(path,allow_pickle=False) as z:
        w=z['world'].astype(float);im=z['image'].astype(float);c=np.minimum(z['visibility'],z['presence']);det=z['detected'].astype(bool)
        fps=float(z['fps']);aspect=float(z['aspect_ratio'])
    if w.ndim!=3 or w.shape[1:]!=(33,3) or im.shape!=w.shape or c.shape!=w.shape[:2]:raise ValueError('Invalid MediaPipe33 pose shapes')
    if abs(fps-15)>1e-5 or not np.isfinite(aspect) or not .2<aspect<5:raise ValueError('Invalid FPS or aspect ratio')
    # A single more-visible anatomical side is used for the whole clip.
    sets=[(11,13,15,23,25,27,0),(12,14,16,24,26,28,0)]
    masks=[]
    for js in sets:
        core=list(js[:4]);masks.append(det&(c[:,core]>=.5).all(axis=1)&np.isfinite(im[:,core]).all(axis=(1,2)))
    side=int(np.argmax([m.sum() for m in masks]));mask=masks[side];idx=np.flatnonzero(mask)
    if len(idx)<29:raise ValueError('Fewer than 29 reliable shoulder/elbow/wrist/hip observations')
    s,e,r,h,k,a,n=sets[side];w=w[idx];im=im[idx];c=c[idx];xy=im[:,:,:2].copy();xy[:,:,0]*=aspect
    scale=np.maximum(np.linalg.norm(xy[:,s]-xy[:,h],axis=1),.02)
    channels={}
    def add(name,values,joints):
        values=np.asarray(values,float).copy();values[(c[:,joints]<.5).any(axis=1)]=np.nan;values[~np.isfinite(values)]=np.nan
        channels[name]=np.clip(values,-5,5)
    def angle(points,js):
        b1,b2,b3=js;u=points[:,b1]-points[:,b2];v=points[:,b3]-points[:,b2];den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        value=np.arccos(np.clip((u*v).sum(axis=1)/np.maximum(den,1e-8),-1,1))/np.pi;value[den<1e-6]=np.nan;return value
    for space,points in [('image',xy),('world',w)]:
        for name,js in [('elbow',(s,e,r)),('shoulder',(e,s,h)),('body_line',(s,h,a)),('knee',(h,k,a)),('head_line',(n,s,h))]:add(space+'_'+name,angle(points,js),list(js))
        torso=points[:,s]-points[:,h];length=np.linalg.norm(torso,axis=1)
        add(space+'_torso_inclination',np.arccos(np.clip(abs(torso[:,1])/np.maximum(length,1e-8),0,1))/np.pi,[s,h])
    arm=np.linalg.norm(xy[:,s]-xy[:,e],axis=1)+np.linalg.norm(xy[:,e]-xy[:,r],axis=1)
    add('image_arm_reach',np.linalg.norm(xy[:,s]-xy[:,r],axis=1)/np.maximum(arm,.02),[s,e,r])
    add('image_shoulder_height',(xy[:,r,1]-xy[:,s,1])/scale,[s,r,h])
    add('image_hip_height',(xy[:,r,1]-xy[:,h,1])/scale,[r,h,s])
    dx=xy[:,a,0]-xy[:,s,0];predicted_y=xy[:,s,1]+(xy[:,h,0]-xy[:,s,0])*(xy[:,a,1]-xy[:,s,1])/np.where(abs(dx)>.03,dx,np.nan)
    add('image_hip_sag',(xy[:,h,1]-predicted_y)/scale,[s,h,a])
    flex=channels['image_elbow'];low,high=np.nanquantile(flex,[.2,.8]);down=flex<=low;up=flex>=high
    names=[];features=[]
    for name in sorted(channels):
        x=channels[name];finite=np.isfinite(x);values=x[finite]
        if len(values)>=5:
            q=np.quantile(values,[.05,.25,.5,.75,.95]);stats=list(q)+[values.std(),q[-1]-q[0]]
            adjacency=finite[:-1]&finite[1:]&(np.diff(idx)==1);speed=np.abs(np.diff(x)[adjacency])*fps
            stats.append(np.quantile(speed,.9) if len(speed) else np.nan)
            bottom=x[down&finite];top=x[up&finite];bottom=np.median(bottom) if len(bottom)>=3 else np.nan;top=np.median(top) if len(top)>=3 else np.nan
            stats+=[bottom,top,top-bottom]
        else:stats=[np.nan]*11
        features.extend(stats);names.extend(name+'_'+suffix for suffix in ('q05','q25','q50','q75','q95','std','span','speed90','bottom','top','phase_delta'))
    return np.asarray(features,np.float32),names,dict(reliable_frames=len(idx),source_frames=len(mask),dominant_side=['left','right'][side],pose_coverage=len(idx)/len(mask))
