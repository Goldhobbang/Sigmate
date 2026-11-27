from pathlib import Path
import json,tempfile
import numpy as np
import torch
torch.set_num_threads(4)
from sigmate_quality_runtime_improved import QualityModel
from sigmate_quality_runtime_v2 import QualityModel as LegacyModel
R=Path('/workspace');D=R/'sigmate_models_improved_v1';m=QualityModel(D);legacy=LegacyModel(R/'sigmate_models_v2')
rows=[json.loads(s) for s in (R/'sigmate_training_windows_v2/test_windows.jsonl').read_text().splitlines()];checks=[];defaults=[]
for ex in ('push_up','squat'):
    references=json.loads((D/(ex+'_reference_predictions.json')).read_text())
    for ref in references:
        windows=[r for r in rows if r['exercise']==ex and r['video']==ref['video']]
        result=m.predict_npz(ref['array_path'],ex,windows=windows)
        expected=ref['probability_good'];actual=result['score_good']
        assert actual is not None,(ex,ref['video'],result)
        np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-6)
        default=m.predict_npz(ref['array_path'],ex);old=legacy.predict_npz(ref['array_path'],ex)
        defaults.append(dict(exercise=ex,video=ref['video'],actual=ref['actual'],legacy_label=old['label'],updated_label=default['label'],updated_status=default['status']))
        checks.append(dict(exercise=ex,video=ref['video'],parity=True))
# Missing confidence/pose must not emit a confident quality label.
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'empty.npz';np.savez(p,world=np.full((32,33,3),np.nan,np.float32),image=np.full((32,33,3),np.nan,np.float32),visibility=np.zeros((32,33)),presence=np.zeros((32,33)),detected=np.zeros(32,bool),selected_boxes=np.full((32,4),np.nan),fps=np.array(15.))
    for ex in ('push_up','squat'):assert m.predict_npz(p,ex)['status']=='unable_to_assess'
report=dict(cold_process_model_reload=True,reference_prediction_parity_count=len(checks),reference_prediction_parity=True,missing_pose_abstention=True,default_pipeline_predictions=defaults)
for ex in ('push_up','squat'):
    rr=[a for a in defaults if a['exercise']==ex]
    report[ex+'_default_pipeline']=dict(count=len(rr),legacy_correct=sum((a['legacy_label']=='good')==bool(a['actual']) for a in rr if a['legacy_label'] is not None),updated_correct=sum((a['updated_label']=='good')==bool(a['actual']) for a in rr if a['updated_label'] is not None),updated_unavailable=sum(a['updated_label'] is None for a in rr))
(D/'verification.json').write_text(json.dumps(report,indent=2))
print('COLD_RELOAD_AND_ALL_37_REFERENCE_PREDICTIONS_VERIFIED',json.dumps({k:v for k,v in report.items() if k!='default_pipeline_predictions'}))
