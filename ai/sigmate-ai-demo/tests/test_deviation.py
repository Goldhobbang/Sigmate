import numpy as np
import pytest
from sigmate_ai.deviation.model import DeviationPredictor,prepare,fit,feedback
from sigmate_ai.coach.reference import load_reference
from pathlib import Path

def test_missing_pose_abstains_instead_of_returning_zero():
 out=DeviationPredictor({'schema_version':1,'method':'good_only_dtw','profiles':{}}).predict(np.full((48,17,2),np.nan),'squat')
 assert out['available'] is False and out['deviation_score'] is None

def test_good_only_calibration_is_independent_and_quantiles_ordered():
 ref=load_reference(Path(__file__).resolve().parents[1]/'artifacts/mmfit/squat.json')
 p=np.asarray(ref['pose_mean'])
 train=[prepare(p*(1+i*.01)) for i in range(8)]
 cal=[prepare(p+np.array([i*.03,0])) for i in range(5)]
 model=fit(train,cal,'squat')
 assert model['train_good_reps']==8 and model['calibration_good_reps']==5
 assert np.all(np.asarray(model['q99'])>=np.asarray(model['q95']))
 with pytest.raises(ValueError):fit(train,cal[:2],'squat')

def test_directional_feedback_preserves_anatomical_side_and_phase():
 out=feedback(14,0,[.4,.01],0,3,2)
 assert out['joint']=='right_knee' and out['direction']=='inward'
 assert '내려갈 때' in out['cue'] and '오른쪽 무릎' in out['cue']

def test_export_abstains_and_does_not_expose_binary_labels():
 root=Path(__file__).resolve().parents[1]/'artifacts/deviation/normal-bundle.json'
 if not root.exists():pytest.skip('fit first')
 model=DeviationPredictor(root)
 for profile,views in model.bundle['profiles'].items():
  p=np.asarray(views['all']['pose_mean'])
  out=DeviationPredictor(root,profile).predict(p,views['all']['exercise'])
  assert out['available'] and out['deviation_score']>=0
  assert len(out['joint_phase_feedback'])<=2
  assert not {'bad_probability','good_probability','label'}&out.keys()
