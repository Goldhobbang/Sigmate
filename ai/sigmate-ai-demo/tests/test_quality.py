from pathlib import Path
import numpy as np
import pytest
from sigmate_ai.quality.data import parse_name
from sigmate_ai.quality.inference import pooled,quality_probability,view_probability,QualityPredictor
from sigmate_ai.coach.reference import save_json

def test_original_labels_and_subject_view_parse():
    meta=parse_name('subject_023_push_up_bad_diagonal.mp4')
    assert meta==dict(subject=23,exercise='push_up',label=1,original_label='bad',view='diagonal')
    with pytest.raises(ValueError):parse_name('unlabelled.mp4')

def test_finite_pooling_and_linear_probability():
    x=np.zeros((48,35));x[:,4]=np.nan
    p=pooled(x)
    assert p.shape==(140,) and np.isnan(p[[4,39,74,109]]).all()
    model={'kind':'linear','mean':np.zeros(143),'scale':np.ones(143),
           'coef':np.zeros(143),'intercept':np.log(3)}
    assert quality_probability(x,2,model)==pytest.approx(.75)

def test_classifier_abstains_without_observable_body(tmp_path):
    file=tmp_path/'model.json'
    save_json(file,{'schema_version':1,'exercises':{}})
    result=QualityPredictor(file).predict(np.full((48,17,2),np.nan),'squat')
    assert not result['available'] and result['bad_probability'] is None

def test_tiny_cnn_export_matches_torch_without_runtime_torch_dependency():
    import sys
    sys.path.append('/usr/local/lib/python3.12/dist-packages')
    import torch
    from sigmate_ai.quality.train import TinyCNN
    torch.manual_seed(9)
    model=TinyCNN().eval()
    x=np.random.default_rng(3).normal(size=(48,35)).astype(np.float32)
    export={'kind':'cnn','mean':np.zeros(35),'scale':np.ones(35)}
    export.update({k.replace('.','_'):v.detach().numpy() for k,v in model.state_dict().items()})
    with torch.no_grad():
        expected=torch.softmax(model(torch.tensor(x[None]),torch.tensor([[0.,1.,0.]])),-1)[0,1].item()
    assert quality_probability(x,1,export)==pytest.approx(expected,abs=1e-6)

def test_all_missing_reference_std_has_no_warning():
    import warnings
    from sigmate_ai.coach.reference import finite_std
    with warnings.catch_warnings():
        warnings.simplefilter('error',RuntimeWarning)
        out=finite_std(np.array([[np.nan,1.],[np.nan,3.]]),axis=0)
    assert np.isnan(out[0]) and out[1]==1

def test_short_rom_attempts_get_counted_and_cued_in_extended_mode():
    from sigmate_ai.coach.counter import AdaptiveCounter
    from sigmate_ai.coach.reference import load_reference,LiveCoach
    c=AdaptiveCounter(min_range=12)
    angles=145+8*np.cos(np.linspace(0,6*np.pi,430))
    for value in angles:c.update(value)
    assert c.count==3
    ref=load_reference(Path(__file__).resolve().parents[1]/'artifacts/mmfit/push_up.json')
    coach=LiveCoach(ref,counter_options={'min_range':12})
    cues=set()
    for value in angles:
        p=np.zeros((17,2))
        for shoulder,elbow,wrist,hip,knee,ankle,y in [(5,7,9,11,13,15,-.3),(6,8,10,12,14,16,.3)]:
            p[shoulder]=[0,y];p[elbow]=[1,y]
            p[wrist]=[1-np.cos(np.radians(value)),y+np.sin(np.radians(value))]
            p[hip]=[4,y];p[knee]=[6,y];p[ankle]=[8,y]
        cues.update(coach.update(p)['cues'])
    assert '가슴을 더 내려요!' in cues


def test_view_template_regression_guard_preserves_default_envelopes():
    from copy import deepcopy
    from sigmate_ai.coach.reference import LiveCoach,load_reference
    ref=load_reference(Path(__file__).resolve().parents[1]/'artifacts/mmfit/push_up.json')
    candidate=deepcopy(ref);candidate['view']='side'
    candidate['feature_mean']=(np.asarray(ref['feature_mean'])+10).tolist()
    candidate['cue_priority']={'short_rom':2.0}
    class Predictor:
        def predict(self,pose,exercise):
            return {'available':True,'bad_probability':.9,'good_probability':.1,
                    'view':'side','view_confidence':1.0}
    coach=LiveCoach(ref,quality_predictor=Predictor(),view_references={'side':candidate})
    pose=np.asarray(ref['pose_mean'])
    for frame in pose[:24]:coach.update(frame)
    assert coach.ref.get('view') is None
    np.testing.assert_array_equal(coach.mean,ref['feature_mean'])
    assert coach.ref['cue_priority']['short_rom']==2
    experimental=LiveCoach(ref,quality_predictor=Predictor(),view_references={'side':candidate},use_view_templates=True)
    for frame in pose[:24]:experimental.update(frame)
    assert experimental.ref['view']=='side'
