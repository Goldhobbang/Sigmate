from pathlib import Path
import json,tempfile
import numpy as np
from sigmate_rep_runtime import RepetitionQualityModel
from sigmate_pushup_side_runtime import SideQualityModel
R=Path('/workspace/sigmate_pushup_rep_v2');m=RepetitionQualityModel(R);primary=SideQualityModel()
refs=json.loads((R/'test_predictions.json').read_text());operational=[]
for ref in refs:
    out=m.predict_npz(ref['array_path'],view='side')
    np.testing.assert_allclose(out['score_good'],ref['score_good'],rtol=0,atol=1e-10)
    assert len(out['repetitions'])==ref['repetitions']
    operational.append(dict(video=ref['video'],status=out['status'],label=out['label'],actual=ref['actual']))
assert m.predict_npz(refs[0]['array_path'])['label'] is None
assert m.predict_npz(refs[0]['array_path'],view='front')['label'] is None
with tempfile.TemporaryDirectory() as d:
    with np.load(refs[0]['array_path'],allow_pickle=False) as z:data={k:z[k] for k in z.files}
    data['visibility']=np.zeros_like(data['visibility']);data['presence']=np.zeros_like(data['presence'])
    p=Path(d)/'missing.npz';np.savez_compressed(p,**data)
    assert m.predict_npz(p,view='side')['reason']=='no_reliable_repetitions'
    data['pose_model_sha256']=np.array('wrong');np.savez_compressed(p,**data)
    assert m.predict_npz(p,view='side')['label'] is None
old=json.loads((primary.root/'test_predictions.json').read_text())
for ref in old:
    out=primary.predict_npz(ref['array_path'],view='side')
    np.testing.assert_allclose(out['score_good'],ref['score_good'],rtol=0,atol=1e-10)
report=dict(cold_reload=True,repetition_prediction_parity=len(refs),primary_model_prediction_parity=len(old),non_side_refused=True,missing_pose_abstention=True,pose_checksum_guard=True,experimental_operational_predictions=operational)
(R/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('REP_COLD_VERIFICATION_PASSED',json.dumps(report))
