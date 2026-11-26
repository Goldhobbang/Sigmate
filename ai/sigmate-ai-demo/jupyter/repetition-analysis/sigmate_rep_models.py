"""Clip-label models on bags of repetitions; no invented repetition labels."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

def pool(bag):
    if not len(bag):raise ValueError('No reliable repetitions')
    with np.errstate(invalid='ignore'):
        return np.nanquantile(bag,[.1,.5,.9],axis=0).reshape(-1)

class RepPooled:
    def __init__(self,kind='svm'):
        classifier=SVC(C=1,gamma='scale',class_weight='balanced') if kind=='svm' else LogisticRegression(C=.1,class_weight='balanced',max_iter=1000)
        self.pipeline=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),classifier)
    def fit(self,bags,y):
        self.pipeline.fit(np.stack([pool(b) for b in bags]),y);return self
    def predict_good(self,bags):
        x=np.stack([pool(b) for b in bags])
        return self.pipeline.predict_proba(x)[:,1] if hasattr(self.pipeline,'predict_proba') else expit(self.pipeline.decision_function(x))

class RepMIL:
    """Soft-min of good margins: bad clips need not make every repetition bad."""
    def __init__(self,penalty=.1,temperature=1.):self.penalty=penalty;self.temperature=temperature
    def transform(self,bag):
        x=np.where(np.isfinite(bag),bag,self.median_)
        return np.clip((x-self.mean_)/self.scale_,-8,8)
    def objective(self,theta,bags,y,weights):
        w=theta[:-1];b=theta[-1];loss=0.;gradient=np.zeros_like(theta)
        for bag,label,weight in zip(bags,y,weights):
            margins=bag@w+b;attention=softmax(-margins/self.temperature)
            value=-self.temperature*(logsumexp(-margins/self.temperature)-np.log(len(margins)))
            loss+=weight*(np.logaddexp(0,value)-label*value)
            error=weight*(expit(value)-label)
            gradient[:-1]+=error*(attention[:,None]*bag).sum(axis=0);gradient[-1]+=error
        loss/=len(y);gradient/=len(y)
        loss+=.5*self.penalty*(w@w);gradient[:-1]+=self.penalty*w
        return float(loss),gradient
    def fit(self,bags,y):
        x=np.concatenate(bags).astype(float);self.median_=np.nanmedian(x,axis=0);self.median_=np.nan_to_num(self.median_)
        x=np.where(np.isfinite(x),x,self.median_);self.mean_=x.mean(axis=0);self.scale_=np.maximum(x.std(axis=0),1e-3)
        normalized=[self.transform(b) for b in bags];y=np.asarray(y)
        weights=np.asarray([len(y)/(2*max(1,(y==k).sum())) for k in y])
        initial=np.zeros(x.shape[1]+1)
        result=minimize(self.objective,initial,args=(normalized,y,weights),method='L-BFGS-B',jac=True,options={'maxiter':300,'ftol':1e-10})
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():raise ValueError('MIL optimization failed')
        self.coef_=result.x[:-1];self.intercept_=float(result.x[-1]);self.optimization_success_=bool(result.success)
        return self
    def predict_good(self,bags):
        probabilities=[]
        for bag in bags:
            margins=self.transform(bag)@self.coef_+self.intercept_
            value=-self.temperature*(logsumexp(-margins/self.temperature)-np.log(len(margins)))
            probabilities.append(expit(value))
        return np.asarray(probabilities)
    def repetition_scores(self,bag):return expit(self.transform(bag)@self.coef_+self.intercept_)

def create_model(kind):
    return RepMIL(penalty=float(kind.split('_')[1])) if kind.startswith('mil_') else RepPooled(kind)
