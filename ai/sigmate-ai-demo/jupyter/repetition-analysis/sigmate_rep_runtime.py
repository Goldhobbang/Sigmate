from pathlib import Path
import hashlib,json,uuid
import numpy as np,joblib
from sigmate_rep_features import analyze_pose,REP_NAMES,CONTRACT

class RepetitionQualityModel:
    def __init__(self,model_dir=None):
        self.root=Path(model_dir or Path(__file__).parent/'sigmate_pushup_rep_v2')
        self.contract=json.loads((self.root/'contract.json').read_text());c=self.contract
        if c['schema']!='sigmate-pushup-repetitions-v2' or c['rep_feature_names']!=REP_NAMES or c['segmentation']!=CONTRACT:raise ValueError('Feature contract mismatch')
        p=self.root/c['model_file']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=c['model_sha256']:raise ValueError('Model checksum mismatch')
        self.model=joblib.load(p)
    def unable(self,reason,quality=None):
        return dict(exercise='push_up',view='side',status='unable_to_assess',label=None,score_good=None,reason=reason,feedback='측면에서 전신이 보이도록 두 번 이상 움직여 주세요.',quality=quality,repetitions=[],model_version=self.contract['model_version'])
    def predict_npz(self,path,view=None):
        if view!='side':return self.unable('side_view_confirmation_required')
        c=self.contract
        try:
            with np.load(path,allow_pickle=False) as z:
                if str(z['pose_source'].item())!=c['pose_source'] or str(z['pose_model_sha256'].item())!=c['pose_model_sha256']:raise ValueError('Pose pipeline mismatch')
            bag,q=analyze_pose(path)
            if not len(bag):return self.unable('no_reliable_repetitions',q)
            p=float(self.model.predict_good([bag])[0])
            if not np.isfinite(p):raise ValueError('Non-finite model score')
            label='good' if p>=.5 else 'bad'
            enough=len(bag)>=2 and q['repetition_coverage']>=.2
            confident=abs(p-.5)>=c['uncertainty_margin']
            status=('correct' if label=='good' else 'needs_correction') if enough and confident else 'unable_to_assess'
            reps=q.pop('repetitions');q['repetition_count']=len(reps)
            # MIL scores are weakly supervised model estimates, never repetition ground truth.
            if hasattr(self.model,'repetition_scores'):
                for r,value in zip(reps,self.model.repetition_scores(bag)):r['weak_model_score_good']=float(value)
            return dict(exercise='push_up',view='side',status=status,label=label,score_good=p,
                        score_is_calibrated=False,reason='insufficient_repetition_coverage' if not enough else 'uncertain_model_score' if not confident else 'model_prediction',
                        feedback={'correct':'영상 전체를 올바른 자세로 분류했습니다.','needs_correction':'영상 전체를 교정이 필요한 자세로 분류했습니다.','unable_to_assess':'판정을 보류했습니다. 촬영 상태와 반복 동작을 확인해 주세요.'}[status],
                        quality=q,repetitions=reps,label_scope='clip',repetition_labels_available=False,
                        repetition_form_accuracy_measured=False,specific_error_types=[],model_version=c['model_version'])
        except (ValueError,KeyError,IndexError,FloatingPointError) as error:return self.unable(str(error))
    def analyze_video(self,path,view=None):
        if view!='side':return self.unable('side_view_confirmation_required')
        import cv2
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():raise ValueError('Video cannot be opened')
        width=cap.get(cv2.CAP_PROP_FRAME_WIDTH);height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT);cap.release()
        if width<=0 or height<=0:raise ValueError('Invalid dimensions')
        c=self.contract;pose=Path(__file__).parent/c['pose_model']
        if not pose.exists() or hashlib.sha256(pose.read_bytes()).hexdigest()!=c['pose_model_sha256']:raise ValueError('Pose model missing or mismatched')
        root=self.root/'inference';root.mkdir(exist_ok=True);target=root/(uuid.uuid4().hex+'.npz')
        if c['pose_source']=='lite':
            from sigmate_quality_runtime_v2 import extract_video
            extract_video(path,target,pose_model=pose)
        else:
            from sigmate_extract_v4 import extract_video
            extract_video(path,'push_up',target,model_path=pose)
        with np.load(target,allow_pickle=False) as z:data={k:z[k] for k in z.files}
        data.update(aspect_ratio=np.array(width/height),pose_source=np.array(c['pose_source']),pose_model_sha256=np.array(c['pose_model_sha256']))
        np.savez_compressed(target,**data);result=self.predict_npz(target,view='side');result['pose_archive']=str(target)
        if result['repetitions']:
            preview=target.with_suffix('.jpg');render_repetitions(path,target,result,preview);result['repetition_preview']=str(preview)
        target.with_suffix('.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
        return result

def render_repetitions(video,archive,result,destination):
    import cv2
    repetitions=result['repetitions'][:5]
    canvas=np.full((len(repetitions)*212,640,3),255,np.uint8)
    with np.load(archive,allow_pickle=False) as z:p=z['image'];confidence=np.minimum(z['visibility'],z['presence'])
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS)
    for row,r in enumerate(repetitions):
        for col,phase in enumerate(('start_frame','bottom_frame')):
            t=r[phase];cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*fps/15));ok,frame=cap.read()
            if not ok:continue
            frame=cv2.resize(frame,(320,180))
            for a,b in ((11,13),(13,15),(11,23),(23,25),(25,27),(12,14),(14,16),(12,24),(24,26),(26,28)):
                if np.isfinite(p[t,[a,b]]).all():
                    color=(0,220,0) if min(confidence[t,a],confidence[t,b])>=.5 else (0,140,255)
                    cv2.line(frame,tuple((p[t,a,:2]*[320,180]).astype(int)),tuple((p[t,b,:2]*[320,180]).astype(int)),color,2)
            canvas[row*212+30:row*212+210,col*320:(col+1)*320]=frame
            text=f'R{r["index"]} '+('start' if col==0 else 'bottom')+f' {t/15:.2f}s'
            cv2.putText(canvas,text,(col*320+4,row*212+21),0,.55,(0,0,0),1,cv2.LINE_AA)
    cap.release();cv2.imwrite(str(destination),canvas)
