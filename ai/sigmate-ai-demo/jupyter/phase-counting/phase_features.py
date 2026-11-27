"""Causal, aspect-corrected side-view observations; no quality labels are read."""
from dataclasses import dataclass
import numpy as np

FEATURE_CONTRACT = {
    'version': 'side-joint-angle-v2', 'coordinate_space': 'aspect_corrected_image_xy',
    'minimum_confidence': 0.5, 'side_hold_seconds': 0.4,
    'push_up_maximum_torso_tilt_degrees': 65.0,
    'supported_views': ['side'], 'angle_joints': {'push_up': [[11,13,15],[12,14,16]],
                                               'squat': [[23,25,27],[24,26,28]]},
    'actor_continuity': {'minimum_anchor_confidence':0.5,'maximum_gap_seconds':0.6,
                         'horizontal_jump':0.18,'anchor_distance_jump':0.35,
                         'torso_scale_ratio_jump':2.5},
}


class ActorContinuity:
    """Do not mistake normal vertical exercise motion or noisy extremities for a new person."""
    def __init__(self):self.anchor=None;self.scale=None;self.last_seen=None

    def update(self,image,visibility,presence,timestamp,detected=True):
        if not detected:return False
        p=np.asarray(image,float)[:,:2];confidence=np.minimum(visibility,presence)
        ids=[j for j in (11,12,23,24) if confidence[j]>=.5 and np.isfinite(p[j]).all()]
        if len(ids)<2:return False
        anchor=p[ids].mean(axis=0)
        shoulders=[j for j in (11,12) if j in ids];hips=[j for j in (23,24) if j in ids]
        scale=float(np.linalg.norm(p[shoulders].mean(axis=0)-p[hips].mean(axis=0))) if shoulders and hips else None
        changed=self.last_seen is not None and timestamp-self.last_seen>.6
        if self.anchor is not None:
            delta=np.abs(anchor-self.anchor);distance=float(np.linalg.norm(delta))
            changed |= bool(delta[0]>.18 and distance>.35)
            if scale is not None and self.scale is not None and min(scale,self.scale)>.01:
                changed |= bool(max(scale/self.scale,self.scale/scale)>2.5 and distance>.2)
        self.anchor=anchor;self.scale=scale;self.last_seen=timestamp
        return bool(changed)


def angle_degrees(a, b, c):
    u=np.asarray(a,float)-b;v=np.asarray(c,float)-b
    denominator=np.linalg.norm(u)*np.linalg.norm(v)
    if not np.isfinite(denominator) or denominator<1e-8:return None
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/denominator,-1,1))))


@dataclass
class Observation:
    angle: float | None
    confidence: float
    side: str | None
    reason: str


class AngleObserver:
    def __init__(self, exercise):
        if exercise not in FEATURE_CONTRACT['angle_joints']:raise ValueError('Unsupported exercise')
        self.exercise=exercise;self.side=None;self.last_side_time=None

    def reset(self):self.side=None;self.last_side_time=None

    def update(self, image, visibility, presence, timestamp, aspect_ratio, detected=True):
        if not detected:return Observation(None,0.,None,'pose_missing')
        p=np.asarray(image,float);confidence=np.minimum(visibility,presence)
        if p.shape not in ((33,2),(33,3)) or np.shape(confidence)!=(33,):raise ValueError('Expected 33 landmarks')
        if not np.isfinite(aspect_ratio) or not .2<aspect_ratio<5:raise ValueError('Invalid aspect ratio')
        p=p[:,:2].copy();p[:,0]*=aspect_ratio;choices=[]
        for side,chain in enumerate(FEATURE_CONTRACT['angle_joints'][self.exercise]):
            required=chain+[11+side,23+side]
            if not (np.isfinite(p[required]).all() and np.isfinite(confidence[required]).all() and (confidence[required]>=.5).all()):
                choices.append(None);continue
            shoulder,hip=p[11+side],p[23+side]
            tilt=float(np.degrees(np.arctan2(abs(shoulder[1]-hip[1]),abs(shoulder[0]-hip[0]))))
            if self.exercise=='push_up' and tilt>65:choices.append(None);continue
            if self.exercise=='squat' and shoulder[1]>=hip[1]:choices.append(None);continue
            a,b,c=p[chain];lengths=[np.linalg.norm(a-b),np.linalg.norm(c-b)]
            if min(lengths)<.012:choices.append(None);continue
            value=angle_degrees(a,b,c)
            choices.append((value,float(min(confidence[required])),float(sum(lengths))))
        if self.side is not None and choices[self.side] is not None:
            selected=self.side
        elif self.side is not None and self.last_side_time is not None and timestamp-self.last_side_time<.4:
            return Observation(None,0.,['left','right'][self.side],'waiting_for_same_side')
        else:
            usable=[i for i,x in enumerate(choices) if x is not None]
            if not usable:return Observation(None,0.,None,'unreliable_joints_or_actor')
            selected=max(usable,key=lambda i:choices[i][1]*choices[i][2])
        changed=self.side is not None and selected!=self.side
        self.side=selected;self.last_side_time=timestamp
        angle,score,_=choices[selected]
        return Observation(angle,score,['left','right'][selected],'side_changed' if changed else 'observed')


def archive_observations(path, exercise):
    with np.load(path,allow_pickle=False) as z:
        p=z['image'];vis=z['visibility'];presence=z['presence'];detected=z['detected']
        aspect=float(z['aspect_ratio']);times=z['timestamps_ms'].astype(float)/1000
        breaks=z['identity_break'] if 'identity_break' in z.files else np.zeros(len(p),bool)
    observer=AngleObserver(exercise);angles=[];confidences=[];sides=[]
    for i,t in enumerate(times):
        if breaks[i]:observer.reset()
        o=observer.update(p[i],vis[i],presence[i],t,aspect,bool(detected[i]))
        angles.append(np.nan if o.angle is None else o.angle);confidences.append(o.confidence);sides.append(o.side)
    return np.asarray(angles),np.asarray(times),np.asarray(confidences),sides,np.asarray(breaks,bool)
