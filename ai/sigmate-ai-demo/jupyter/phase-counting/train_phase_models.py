"""Fit two exercise-specific mixture models without inventing phase labels."""
from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,platform
import numpy as np
from sklearn.mixture import GaussianMixture
from importlib.metadata import version
from phase_features import archive_observations,FEATURE_CONTRACT
from phase_model import STATES,PhaseModel
from phase_counter import CounterConfig
from phase_video import count_archive,PIPELINE_VERSION,POSE_SHA256

SEED=20261128
TEST_SUBJECTS={'005','011','013','021'}
VALIDATION_SUBJECTS={'002','008','014'}


def train(cache,output):
    output.mkdir(parents=True,exist_ok=True);report={};manifest=[]
    # Exact duplicate videos under different participant names link those IDs.
    parent={};hash_subjects={}
    def find(s):
        parent.setdefault(s,s)
        if parent[s]!=s:parent[s]=find(parent[s])
        return parent[s]
    for path in sorted(cache.glob('*/*.npz')):
        subject=path.stem.split('_')[1];find(subject)
        with np.load(path,allow_pickle=False) as z:source=str(z['source_video_sha256'])
        if source in hash_subjects:
            a,b=find(subject),find(hash_subjects[source]);parent[max(a,b)]=min(a,b)
        hash_subjects[source]=subject
    groups={}
    for subject in parent:groups.setdefault(find(subject),[]).append(subject)
    assignment={}
    for group,members in groups.items():
        split='test' if set(members)&TEST_SUBJECTS else 'validation' if set(members)&VALIDATION_SUBJECTS else 'train'
        for subject in members:assignment[subject]=split
    for exercise in ('squat','push_up'):
        rows=[]
        for path in sorted((cache/exercise).glob('*.npz')):
            subject=path.stem.split('_')[1]
            split=assignment[subject]
            angles,times,conf,sides,breaks=archive_observations(path,exercise)
            valid=np.isfinite(angles)
            with np.load(path,allow_pickle=False) as z:
                assert str(z['pipeline_version'])==PIPELINE_VERSION and str(z['pose_model_sha256'])==POSE_SHA256
                mp_version=str(z['mediapipe_version']);source_sha=str(z['source_video_sha256'])
            rows.append(dict(archive=str(path),subject_id=subject,subject_group=find(subject),split=split,angles=angles[valid],
                             frames=len(angles),observed_frames=int(valid.sum()),source_sha256=source_sha,mediapipe_version=mp_version))
        if not rows:raise ValueError('No archives for '+exercise)
        train_subjects=sorted({r['subject_id'] for r in rows if r['split']=='train'})
        if len(train_subjects)<3:raise ValueError('At least three training participants are required')
        train_groups=sorted({r['subject_group'] for r in rows if r['split']=='train'})
        assert not {r['source_sha256'] for r in rows if r['split']=='train'} & {r['source_sha256'] for r in rows if r['split']!='train'}
        chunks=[]
        for group in train_groups:
            unique={r['source_sha256']:r for r in rows if r['split']=='train' and r['subject_group']==group}
            a=np.concatenate([r['angles'] for r in unique.values()])
            if len(a)<30:continue
            # Equal subject weight; quantiles preserve the empirical marginal distribution.
            chunks.append(np.quantile(a,np.linspace(0,1,400)))
        samples=np.concatenate(chunks).reshape(-1,1)
        model=GaussianMixture(n_components=2,covariance_type='tied',random_state=SEED,n_init=10,
                              reg_covar=4.,max_iter=300).fit(samples)
        if not model.converged_:raise ValueError('Mixture model did not converge')
        order=np.argsort(model.means_[:,0]);means=model.means_[order,0];weights=model.weights_[order];variance=float(model.covariances_[0,0])
        if means[1]-means[0]<12:raise ValueError('Insufficient separation between learned joint-angle modes')
        intercept=float(np.log(weights[1]/weights[0])+(means[0]**2-means[1]**2)/(2*variance))
        slope=float((means[1]-means[0])/variance)
        threshold=lambda p:float((np.log(p/(1-p))-intercept)/slope)
        c=dict(schema='sigmate-phase-gmm-v1',model_version=exercise+'-phase-gmm-v1',exercise=exercise,
               labels=list(STATES[exercise]),feature_contract=FEATURE_CONTRACT,
               training_method='unsupervised_two_component_shared_variance_gaussian_mixture',
               state_semantics='lower joint angle is sit/down; higher joint angle is stand/up',
               means_degrees=means.tolist(),weights=weights.tolist(),shared_variance_degrees_squared=variance,
               learned_angle_thresholds_at_confidence_0_8=dict(low_below=threshold(.2),high_above=threshold(.8)),
               counter_config=asdict(CounterConfig()),training_subjects=train_subjects,
               training_videos=sum(r['split']=='train' for r in rows),training_observations=int(sum(r['observed_frames'] for r in rows if r['split']=='train')),
               independent_training_subject_groups=train_groups,duplicate_video_subject_groups=[v for v in groups.values() if len(v)>1],
               subject_balanced_training_samples=len(samples),seed=SEED,
               ground_truth_phase_labels_available=False,ground_truth_repetition_counts_available=False,
               phase_accuracy=None,count_accuracy=None,confidence_is_calibrated=False,
               supported_view='side',pose_pipeline=PIPELINE_VERSION,pose_model_sha256=POSE_SHA256,
               training_mediapipe_versions=sorted({r['mediapipe_version'] for r in rows if r['split']=='train'}))
        destination=output/(exercise+'.json');destination.write_text(json.dumps(c,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        portable=PhaseModel(destination)
        # Verify that the portable JSON reproduces scikit-learn's ordered probabilities.
        grid=np.linspace(0,180,1001)
        expected=model.predict_proba(grid[:,None])[:,order]
        actual=np.array([list(portable.probabilities(v).values()) for v in grid])
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10)
        counts=[]
        for r in rows:
            result=count_archive(r['archive'],portable)
            counts.append({k:v for k,v in r.items() if k!='angles'}|dict(predicted_repetitions=result['count'],observed_fraction=result['observed_fraction']))
        report[exercise]=dict(model_sha256=portable.sha256,model_file=destination.name,
                              means_degrees=means.tolist(),thresholds=c['learned_angle_thresholds_at_confidence_0_8'],
                              portable_probability_parity=True,training_subjects=train_subjects,
                              validation_subjects=sorted({r['subject_id'] for r in rows if r['split']=='validation'}),
                              test_subjects=sorted({r['subject_id'] for r in rows if r['split']=='test'}),
                              videos=len(rows),training_videos=c['training_videos'],observed_training_frames=c['training_observations'],
                              phase_accuracy=None,count_accuracy=None,reason='No independent phase or count annotations',predictions=counts)
        manifest.extend({k:v for k,v in r.items() if k!='angles'}|dict(exercise=exercise) for r in rows)
        print('PHASE_MODEL_TRAINED',exercise,json.dumps({k:v for k,v in report[exercise].items() if k!='predictions'}),flush=True)
    evaluation=output.parent/'evaluation' if output.name=='models' else output/'evaluation'
    evaluation.mkdir(exist_ok=True)
    (evaluation/'split_protocol.json').write_text(json.dumps(dict(seed=SEED,subject_groups=groups,subject_split_assignment=assignment,duplicate_hashes_link_subjects=True,exact_video_duplicates_kept_in_one_split=True),indent=2)+'\n',encoding='utf-8')
    (evaluation/'training_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (evaluation/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    env={p:version(p) for p in ('numpy','scikit-learn','scipy','mediapipe','opencv-python')}
    env['python']=platform.python_version();(evaluation/'training_environment.json').write_text(json.dumps(env,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,required=True);parser.add_argument('--output',type=Path,default=Path(__file__).parent/'models')
    args=parser.parse_args();train(args.cache,args.output)
