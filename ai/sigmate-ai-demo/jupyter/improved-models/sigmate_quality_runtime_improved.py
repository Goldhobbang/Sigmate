"""Selected trained clip-quality models. Use matching pose pipeline for each exercise."""
from pathlib import Path
import hashlib,json,math,uuid
import numpy as np
import joblib
from sigmate_pose_features_v4 import features
from sigmate_pose_features_v3 import features as phase_features
from sigmate_pose_features_v2 import make_features as legacy_features
from sigmate_quality_runtime_v2 import eligible_windows,extract_video as lite_extract
from sigmate_extract_v4 import extract_video as full_extract

class QualityModel:
    def __init__(self,model_dir=None,exercises=("push_up", "squat")):
        self.root=Path(model_dir or Path(__file__).parent/'sigmate_models_improved_v1');self.models={};self.contracts={}
        for ex in exercises:
            c=json.loads((self.root/(ex+'_contract.json')).read_text());path=self.root/c['model_file']
            if c['exercise']!=ex or c['labels']!=['bad','good']:raise ValueError('Model contract mismatch')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=c['model_sha256']:raise ValueError('Model checksum mismatch')
            if c['model_file'].endswith('.joblib'):model=joblib.load(path)
            else:
                import torch
                torch.set_num_threads(4)
                model=torch.jit.load(str(path),map_location='cpu').eval()
            self.models[ex]=model;self.contracts[ex]=c
    def unable(self,exercise,reason):
        return dict(exercise=exercise,status='unable_to_assess',label=None,score_good=None,probability_good=None,feedback='운동자가 잘 보이도록 촬영해 주세요.',reason=reason,specific_error_types=[],label_scope='clip',model_version=self.contracts[exercise]['model_version'])
    def predict_npz(self,path,exercise,windows=None):
        if exercise not in self.models:raise ValueError('exercise must be push_up or squat')
        c=self.contracts[exercise];m=self.models[exercise]
        try:
            if c['feature_extractor']=='v2':
                windows=windows if windows is not None else eligible_windows(path,exercise)
                if not windows:return self.unable(exercise,'no_usable_motion_windows')
                vector,names,qc=legacy_features(path,windows,exercise)
            elif c['feature_extractor']=='v3':
                windows=windows if windows is not None else eligible_windows(path,exercise)
                if not windows:return self.unable(exercise,'no_usable_motion_windows')
                vector,names,qc=phase_features(path,exercise,windows)
            else:vector,names,qc=features(path,exercise)
            if names!=c['feature_names']:raise ValueError('Feature order mismatch')
            x=vector[c['selected_columns']][None,:]
            if c['model_file'].endswith('.joblib'):
                if hasattr(m,'predict_proba'):p=float(m.predict_proba(x)[0,1])
                else:p=float(1/(1+np.exp(-np.clip(m.decision_function(x)[0],-25,25))))
            else:
                import torch
                with torch.no_grad():p=float(m(torch.from_numpy(x))[0,1])
            if not math.isfinite(p):raise ValueError('Non-finite model output')
            label='good' if p>=.5 else 'bad';coverage=qc['reliable_frames']/max(qc['source_frames'],1)
            confident=abs(p-.5)>=c.get('uncertainty_margin',.1)
            status=('correct' if label=='good' else 'needs_correction') if coverage>=.2 and confident else 'unable_to_assess'
            message={'correct':'올바른 자세로 분류했습니다.','needs_correction':'교정이 필요한 자세로 분류했습니다.','unable_to_assess':'자세 판정을 보류했습니다. 촬영 위치와 운동자 검출을 확인해 주세요.'}[status]
            return dict(exercise=exercise,status=status,label=label,score_good=p,probability_good=None,decision_threshold=.5,feedback=message,reason='insufficient_pose_coverage' if coverage<.2 else 'uncertain_model_score' if not confident else 'model_prediction',specific_error_types=[],label_scope='clip',model_version=c['model_version'],quality=qc,score_semantics=c['score_semantics'],score_is_calibrated=False,live_validation_completed=False)
        except (ValueError,KeyError,IndexError,FloatingPointError) as e:return self.unable(exercise,str(e))
    def analyze_video(self,path,exercise,work_dir=None,pose_model=None,max_seconds=None):
        if exercise not in self.models:raise ValueError('Unsupported exercise')
        root=Path(work_dir or self.root/'inference');root.mkdir(parents=True,exist_ok=True)
        target=root/(uuid.uuid4().hex+'.npz');c=self.contracts[exercise]
        pose=Path(pose_model or Path(__file__).parent/c['pose_model'])
        if not pose.is_file():raise FileNotFoundError('Missing pose model: '+str(pose))
        if c['pose_selection']=='full-exercise-actor-v4':
            if max_seconds is not None:
                raise ValueError('Bounded analysis requires the Lite pose pipeline')
            full_extract(path,exercise,target,pose)
        else:
            lite_extract(path,target,pose_model=pose,max_seconds=max_seconds)
        result=self.predict_npz(target,exercise);result['pose_archive']=str(target)
        target.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
