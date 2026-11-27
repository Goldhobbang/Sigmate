"""Explicitly side-view-only, whole-clip good/bad pushup assessment."""
from pathlib import Path
import hashlib,json,math,uuid
import numpy as np,joblib
from sigmate_pushup_side_features import make_features

class SideQualityModel:
    def __init__(self,model_dir=None):
        self.root=Path(model_dir or Path(__file__).parent/'sigmate_pushup_side_v1')
        self.contract=json.loads((self.root/'contract.json').read_text());c=self.contract
        if c['schema']!='sigmate-pushup-side-v1' or c['view']!='side' or c['labels']!=['bad','good']:raise ValueError('Model contract mismatch')
        p=self.root/c['model_file']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=c['model_sha256']:raise ValueError('Model checksum mismatch')
        self.model=joblib.load(p)
    def unable(self,reason):
        return dict(exercise='push_up',view='side',status='unable_to_assess',label=None,score_good=None,reason=reason,feedback='측면에서 운동자 전신이 보이도록 촬영해 주세요.',label_scope='clip',specific_error_types=[],model_version=self.contract['model_version'])
    def predict_npz(self,path,view=None):
        if view!='side':return self.unable('side_view_confirmation_required')
        c=self.contract
        try:
            with np.load(path,allow_pickle=False) as z:
                if str(z['pose_source'].item())!=c['pose_source']:raise ValueError('Pose pipeline mismatch')
                if str(z['pose_model_sha256'].item())!=c['pose_model_sha256']:raise ValueError('Pose model checksum mismatch')
            vector,names,qc=make_features(path)
            if names!=c['feature_names']:raise ValueError('Feature order mismatch')
            x=vector[c['selected_columns']][None,:]
            if hasattr(self.model,'predict_proba'):p=float(self.model.predict_proba(x)[0,1])
            else:p=float(1/(1+np.exp(-np.clip(self.model.decision_function(x)[0],-25,25))))
            if not math.isfinite(p):raise ValueError('Non-finite model score')
            label='good' if p>=c['decision_threshold'] else 'bad';enough=qc['pose_coverage']>=.2;confident=abs(p-.5)>=c['uncertainty_margin']
            status=('correct' if label=='good' else 'needs_correction') if enough and confident else 'unable_to_assess'
            feedback={'correct':'올바른 자세로 분류했습니다.','needs_correction':'교정이 필요한 자세로 분류했습니다.','unable_to_assess':'자세 판정을 보류했습니다. 촬영 위치와 운동자 검출을 확인해 주세요.'}[status]
            return dict(exercise='push_up',view='side',status=status,label=label,score_good=p,score_kind=c['score_kind'],score_is_calibrated=False,decision_threshold=.5,feedback=feedback,reason='insufficient_pose_coverage' if not enough else 'uncertain_model_score' if not confident else 'model_prediction',quality=qc,label_scope='clip',specific_error_types=[],model_version=c['model_version'])
        except (ValueError,KeyError,IndexError,FloatingPointError) as error:return self.unable(str(error))
    def analyze_video(self,path,view=None,work_dir=None,max_seconds=None):
        if view!='side':return self.unable('side_view_confirmation_required')
        import cv2
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():raise ValueError('Video cannot be opened')
        width=cap.get(cv2.CAP_PROP_FRAME_WIDTH);height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT);cap.release()
        if width<=0 or height<=0:raise ValueError('Invalid video dimensions')
        pose=Path(__file__).parent/self.contract['pose_model']
        if not pose.is_file() or hashlib.sha256(pose.read_bytes()).hexdigest()!=self.contract['pose_model_sha256']:raise ValueError('Missing or mismatched pose model')
        root=Path(work_dir or self.root/'inference');root.mkdir(parents=True,exist_ok=True);target=root/(uuid.uuid4().hex+'.npz')
        if self.contract['pose_source']=='lite':
            from sigmate_quality_runtime_v2 import extract_video
            extract_video(path,target,pose_model=pose,max_seconds=max_seconds)
        else:
            from sigmate_extract_v4 import extract_video
            extract_video(path,'push_up',target,model_path=pose)
        with np.load(target,allow_pickle=False) as z:data={k:z[k] for k in z.files}
        data.update(aspect_ratio=np.array(width/height),pose_source=np.array(self.contract['pose_source']),pose_model_sha256=np.array(self.contract['pose_model_sha256']))
        np.savez_compressed(target,**data);r=self.predict_npz(target,view='side');r['pose_archive']=str(target)
        target.with_suffix('.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8');return r
