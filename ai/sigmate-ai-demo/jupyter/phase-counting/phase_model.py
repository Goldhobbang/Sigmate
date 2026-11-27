"""Portable fitted two-component mixture. Component semantics follow joint flexion."""
from pathlib import Path
import hashlib,json,math
import numpy as np
from phase_features import FEATURE_CONTRACT

STATES={'squat':('sit','stand'),'push_up':('down','up')}


class PhaseModel:
    def __init__(self,path):
        self.path=Path(path);self.contract=json.loads(self.path.read_text(encoding='utf-8'))
        c=self.contract
        if c['schema']!='sigmate-phase-gmm-v1' or c['feature_contract']!=FEATURE_CONTRACT:raise ValueError('Feature contract mismatch')
        self.exercise=c['exercise'];self.labels=tuple(c['labels'])
        if self.labels!=STATES[self.exercise]:raise ValueError('State labels mismatch')
        self.means=np.asarray(c['means_degrees'],float);self.weights=np.asarray(c['weights'],float);self.variance=float(c['shared_variance_degrees_squared'])
        if self.means.shape!=(2,) or not np.isfinite(self.means).all() or not 0<=self.means[0]<self.means[1]<=180:raise ValueError('Invalid learned means')
        if self.weights.shape!=(2,) or not np.isfinite(self.weights).all() or (self.weights<=0).any() or not math.isclose(float(self.weights.sum()),1.,abs_tol=1e-6):raise ValueError('Invalid mixture weights')
        if not np.isfinite(self.variance) or self.variance<=0:raise ValueError('Invalid shared variance')
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()

    def probabilities(self,angle):
        angle=float(angle)
        if not math.isfinite(angle) or not 0<=angle<=180:raise ValueError('Invalid joint angle')
        logits=np.log(self.weights)-.5*(angle-self.means)**2/self.variance
        p=np.exp(logits-logits.max());p/=p.sum()
        return dict(zip(self.labels,map(float,p)))

    def predict(self,angle):
        p=self.probabilities(angle);label=max(p,key=p.get)
        return dict(state=label,confidence=p[label],probabilities=p,confidence_is_calibrated=False)
