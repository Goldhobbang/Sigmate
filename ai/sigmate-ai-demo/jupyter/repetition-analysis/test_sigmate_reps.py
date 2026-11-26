from pathlib import Path
import tempfile
import numpy as np
from sigmate_rep_features import analyze_pose,_fill_short
from sigmate_rep_models import RepMIL

def run():
    x=_fill_short([0,np.nan,np.nan,3,np.nan,np.nan,np.nan,np.nan,8])
    assert np.isfinite(x[:4]).all() and np.isnan(x[4:8]).all()
    n=91;t=np.arange(n);height=.275+.125*np.cos(2*np.pi*t/30)
    p=np.zeros((n,33,3),np.float32)
    for s,e,w,h,k,a in [(11,13,15,23,25,27),(12,14,16,24,26,28)]:
        p[:,w,:2]=[.3,.8];p[:,s,0]=.3;p[:,s,1]=.8-height
        p[:,e,0]=.3+np.sqrt(.21**2-(height/2)**2);p[:,e,1]=.8-height/2
        p[:,h,0]=.6;p[:,h,1]=p[:,s,1]+.01
        p[:,k,0]=.75;p[:,k,1]=p[:,s,1]+.015
        p[:,a,0]=.9;p[:,a,1]=p[:,s,1]+.02
    data=dict(image=p,visibility=np.ones((n,33)),presence=np.ones((n,33)),detected=np.ones(n,bool),fps=np.array(15.),aspect_ratio=np.array(1.),selected_boxes=np.tile([.2,.2,.95,.9],(n,1)))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'synthetic.npz';np.savez(path,**data);features,q=analyze_pose(path)
        assert len(features)==3,q
        assert all(r['start_frame']<r['bottom_frame']<r['end_frame'] for r in q['repetitions'])
        mirror=dict(data);mirror['image']=p.copy();mirror['image'][:,:,0]=1-p[:,:,0]
        np.savez(path,**mirror);other,_=analyze_pose(path)
        np.testing.assert_allclose(features,other,atol=1e-3,rtol=1e-3,equal_nan=True)
        data['visibility'][35:45]=0;np.savez(path,**data);_,q=analyze_pose(path)
        assert not any(r['start_frame']<35 and r['end_frame']>45 for r in q['repetitions'])
    # Check the analytic gradient of the weak-label multiple-instance objective.
    rng=np.random.default_rng(7);bags=[rng.normal(size=(3,4)),rng.normal(size=(2,4))];theta=rng.normal(size=5)*.1
    model=RepMIL(.1);loss,gradient=model.objective(theta,bags,np.array([0,1]),np.ones(2))
    approximate=[]
    for k in range(5):
        plus=theta.copy();minus=theta.copy();plus[k]+=1e-5;minus[k]-=1e-5
        approximate.append((model.objective(plus,bags,np.array([0,1]),np.ones(2))[0]-model.objective(minus,bags,np.array([0,1]),np.ones(2))[0])/2e-5)
    np.testing.assert_allclose(gradient,approximate,atol=1e-6,rtol=1e-5)
    return dict(short_gap_interpolation=True,long_gap_not_bridged=True,synthetic_three_reps=True,chronological_phases=True,horizontal_reflection=True,mil_gradient=True)

if __name__=='__main__':print(run())
