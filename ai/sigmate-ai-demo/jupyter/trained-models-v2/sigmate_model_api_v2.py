"""Backend adapter. No camera access, uploads, or public server launch occurs on import."""
from pathlib import Path
import tempfile
import numpy as np
from sigmate_quality_runtime_v2 import QualityModel

def analyze_landmarks(payload,model):
    if not isinstance(payload,dict):raise ValueError('JSON object required')
    allowed={'exercise','world','visibility','presence','selected_boxes','timestamps_ms','track_id','detected'}
    if set(payload)-allowed:raise ValueError('Unexpected request fields')
    ex=payload.get('exercise')
    if ex not in ('push_up','squat'):raise ValueError('Unsupported exercise')
    if not payload.get('track_id'):return model.unable(ex,'actor_not_selected')
    w=np.asarray(payload.get('world'),dtype=np.float32);v=np.asarray(payload.get('visibility'),dtype=np.float32);p=np.asarray(payload.get('presence'),dtype=np.float32);boxes=np.asarray(payload.get('selected_boxes'),dtype=np.float32);times=np.asarray(payload.get('timestamps_ms'),dtype=float)
    n=len(w) if w.ndim else 0
    if not 32<=n<=900 or w.shape!=(n,33,3) or v.shape!=(n,33) or p.shape!=(n,33) or boxes.shape!=(n,4) or times.shape!=(n,):raise ValueError('Expected 32..900 frames of MediaPipe33 at 15 FPS')
    if not np.isfinite(times).all() or (times<0).any() or (np.diff(times)<=0).any() or (abs(np.diff(times)-1000/15)>8).any():raise ValueError('Invalid 15 FPS timestamps')
    detected=np.asarray(payload.get('detected',[True]*n),dtype=bool)
    if detected.shape!=(n,):raise ValueError('Invalid detected mask')
    if not np.isfinite(w[detected]).all() or not np.isfinite(boxes[detected]).all() or not np.isfinite(v[detected]).all() or not np.isfinite(p[detected]).all():raise ValueError('Non-finite detected landmarks')
    if (v[detected]<0).any() or (v[detected]>1).any() or (p[detected]<0).any() or (p[detected]>1).any() or (boxes[detected]<0).any() or (boxes[detected]>1).any() or (boxes[detected,:2]>boxes[detected,2:]).any():raise ValueError('Invalid confidence or actor box')
    with tempfile.TemporaryDirectory(prefix='sigmate-api-') as tmp:
        path=Path(tmp)/'pose.npz';np.savez(path,world=w,visibility=v,presence=p,selected_boxes=boxes,detected=detected,fps=np.float64(15));return model.predict_npz(path,ex)

def create_app(model_dir=None):
    from fastapi import FastAPI,Body,HTTPException
    model=QualityModel(model_dir);app=FastAPI(title='Sigmate trained posture quality model',version='2.0.0')
    @app.get('/health')
    def health():return {'status':'ok','models':list(model.models)}
    @app.post('/api/v1/pose-quality')
    def quality(payload:dict=Body(...)):
        try:return analyze_landmarks(payload,model)
        except (ValueError,TypeError,OverflowError) as e:raise HTTPException(status_code=422,detail=str(e)) from e
    return app
