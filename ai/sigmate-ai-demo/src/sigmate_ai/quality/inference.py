"""Pure NumPy portable inference; JSON linear/CNN weights, no torch at runtime."""
import json
from pathlib import Path
import numpy as np
from sigmate_ai.coach.geometry import resample,dtw_features
VIEWS=['front','side','diagonal']
def pooled(x):
    x=np.asarray(x,float)
    # Explicit finite reductions: camera missingness never becomes a warning.
    def reduce(fn):
        out=[]
        for col in x.T:
            c=col[np.isfinite(col)]
            out.append(fn(c) if len(c) else np.nan)
        return np.asarray(out)
    return np.concatenate([reduce(np.mean),reduce(np.std),
                           reduce(lambda a:np.percentile(a,10)),reduce(lambda a:np.percentile(a,90))])
def softmax(x):
    z=np.asarray(x,float);z=z-np.max(z,axis=-1,keepdims=True)
    e=np.exp(z);return e/e.sum(axis=-1,keepdims=True)
def standardized(x,model):
    a=np.asarray(x,float);mu=np.asarray(model['mean']);sd=np.asarray(model['scale'])
    return np.clip(np.where(np.isfinite(a),(a-mu)/sd,0),-15,15)
def view_probability(x,model):
    z=standardized(pooled(x),model)
    return softmax(np.asarray(model['coef'])@z+np.asarray(model['intercept']))
def conv1d(x,weight,bias):
    w=np.asarray(weight);b=np.asarray(bias)
    channels,ins,kernel=w.shape
    padded=np.pad(x,((kernel//2,kernel//2),(0,0)))
    y=np.zeros((len(x),channels))
    for k in range(kernel):y+=padded[k:k+len(x)]@w[:,:,k].T
    return np.maximum(y+b,0)
def quality_probability(x,view,model):
    if model['kind']=='linear':
        z=standardized(np.r_[pooled(x),np.eye(3)[view]],model)
        score=float(np.dot(model['coef'],z)+model['intercept'])
        return float(1/(1+np.exp(-np.clip(score,-50,50))))
    z=standardized(x,model)
    h=conv1d(z,model['conv1_weight'],model['conv1_bias'])
    h=conv1d(h,model['conv2_weight'],model['conv2_bias'])
    out=np.asarray(model['fc_weight'])@np.r_[h.mean(0),np.eye(3)[view]]+model['fc_bias']
    return float(softmax(out)[1])
class QualityPredictor:
    def __init__(self,path):
        self.path=Path(path);self.bundle=json.loads(self.path.read_text())
        if self.bundle['schema_version']!=1:raise ValueError('unsupported classifier schema')
    def predict(self,pose,exercise):
        if len(pose)<8:
            return {'available':False,'bad_probability':None,'good_probability':None,
                    'label':'unavailable','view':'unknown','view_confidence':0.}
        x=dtw_features(resample(pose,48))
        if np.isfinite(x).mean()<.65:
            return {'available':False,'bad_probability':None,'good_probability':None,
                    'label':'unavailable','view':'unknown','view_confidence':0.}
        model=self.bundle['exercises'][exercise]
        probs=view_probability(x,model['view_model']);vi=int(np.argmax(probs))
        bad=quality_probability(x,vi,model['quality_model'])
        return {'available':True,'bad_probability':bad,'good_probability':1-bad,
                'label':'bad' if bad>=.5 else 'good',
                'view':VIEWS[vi],'view_confidence':float(probs[vi]),
                 'warning':self.bundle.get('warning_by_exercise',{}).get(exercise),
                'source':'Mendeley v3 clip-label supervision; not joint-error ground truth' }
