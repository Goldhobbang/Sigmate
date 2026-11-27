from pathlib import Path
import json,time,hashlib,warnings
import numpy as np,joblib
import sigmate_quality_model_v3b as B
from sigmate_pose_features_v4 import features
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore',category=FutureWarning);warnings.filterwarnings('ignore',category=RuntimeWarning)
R=Path('/workspace/sigmate_models_v4b');R.mkdir(exist_ok=True)
def save(n,v):(R/n).write_text(json.dumps(v,indent=2,ensure_ascii=False))
CONFIGS=B.CONFIGS+[dict(name='legacy_forest',kind='forest',subset='legacy',setting=8),dict(name='legacy_rbf',kind='rbf',subset='legacy',setting=1)]
def columns(c,phase,size):
    if c['subset']=='legacy':return np.arange(phase,size)
    return np.arange(phase if c['subset']=='phase' else size)
def predict_cv(x,y,g,cfg,phase,splits):
    p=np.zeros(len(y));cols=columns(cfg,phase,x.shape[1])
    for tr,va in splits:
        assert not set(g[tr])&set(g[va]);m=B.model(cfg);m.fit(x[tr][:,cols],y[tr]);p[va]=B.probability(m,x[va][:,cols])
    return p
def dataset(rows):
    xx=[];cc=[];fail=[];names=None
    for row in sorted(rows,key=lambda a:a['video']):
        try:f,current_names,qc=features(row['array_path'],'push_up')
        except ValueError as e:fail.append(dict(video=row['video'],reason=str(e)));continue
        if names is None:names=current_names
        assert names==current_names, 'Inconsistent feature order'
        xx.append(f);cc.append(dict(row,qc=qc));phase=qc['phase_feature_count']
    return np.stack(xx),np.array([c['label']=='good' for c in cc],int),np.array([c['subject_id'] for c in cc]),cc,names,phase,fail
def main():
    save('protocol.json',dict(configs=CONFIGS,threshold=.5,selection='participant grouped development macro F1',test_cohort_reused=True,preprocessing='full-exercise-actor-v4',data_cohort='All original pushup videos with >=29 reliable core frames; no range of motion gate',labels_unmodified=True))
    for _ in range(1800):
        p=Path('/workspace/sigmate_preprocessed_v4/status.json')
        if p.exists() and json.loads(p.read_text()).get('finished'):break
        time.sleep(2)
    else:raise RuntimeError('Extraction did not complete')
    allrows=[json.loads(s) for s in Path('/workspace/sigmate_preprocessed_v4/manifest_quality.jsonl').read_text().splitlines()]
    dev=[r for r in allrows if r['split']!='test'];test=[r for r in allrows if r['split']=='test']
    x,y,g,clips,names,phase,fail=dataset(dev);save('development_rejections.json',fail)
    folds=json.loads(Path('/workspace/sigmate_quality_comparison_v1/protocol.json').read_text())['subject_folds'];outer=[(np.flatnonzero(np.array([folds[s] for s in g])!=k),np.flatnonzero(np.array([folds[s] for s in g])==k)) for k in range(3)]
    np.savez_compressed(R/'push_up_development_features.npz',x=x,y=y,subjects=g)
    comparisons=[];predictions={}
    for cfg in CONFIGS:
        p=predict_cv(x,y,g,cfg,phase,outer);m=B.metrics(y,p);comparisons.append(dict(config=cfg,metrics=m));predictions[cfg['name']]=p
        print('CV_V4',cfg['name'],round(m['accuracy'],4),round(m['macro_f1'],4),flush=True)
    chosen=max(comparisons,key=lambda a:(a['metrics']['macro_f1'],a['metrics']['accuracy']));save('push_up_selection.json',dict(selected=chosen,comparisons=comparisons))
    nested=np.zeros(len(y));choices=[]
    for k,(tr,va) in enumerate(outer):
        inner=list(GroupKFold(3).split(x[tr],y[tr],g[tr]));scores=[]
        for cfg in CONFIGS:
            p=predict_cv(x[tr],y[tr],g[tr],cfg,phase,inner);scores.append((B.metrics(y[tr],p)['macro_f1'],cfg))
        best=max(scores,key=lambda a:a[0])[1];cols=columns(best,phase,x.shape[1]);m=B.model(best);m.fit(x[tr][:,cols],y[tr]);nested[va]=B.probability(m,x[va][:,cols]);choices.append(best['name']);print('NESTED_V4',k,best['name'],B.metrics(y[va],nested[va])['accuracy'],flush=True)
    cfg=chosen['config'];cols=columns(cfg,phase,x.shape[1]);m=B.model(cfg);m.fit(x[:,cols],y);joblib.dump(m,R/'push_up.joblib')
    contract=dict(model_version='quality-v4b-push-up',exercise='push_up',labels=['bad','good'],feature_names=names,selected_columns=cols.tolist(),decision_threshold=.5,uncertainty_margin=.10,required_fps=15,minimum_reliable_frames=29,specific_error_types_trained=False,temporal_error_localization_trained=False,model_file='push_up.joblib',model_sha256=hashlib.sha256((R/'push_up.joblib').read_bytes()).hexdigest(),pose_model='pose_landmarker_full.task',pose_selection='full-exercise-actor-v4')
    save('push_up_contract.json',contract)
    summary=dict(development_clips=len(y),selected=chosen,nested_cv=B.metrics(y,nested),nested_choices=choices,development_rejections=len(fail));save('selection_frozen.json',summary)
    save('push_up_oof_predictions.json',[dict(video=c['video'],subject_id=c['subject_id'],label=c['label'],actual=int(a),probability_good=float(p),nested_probability_good=float(n)) for c,a,p,n in zip(clips,y,predictions[cfg['name']],nested)])
    assert not set(g)&{c['subject_id'] for c in test}
    xt,yt,gt,ct,nt,pt,reject=dataset(test);prob=B.probability(m,xt[:,cols]);save('test_rejections.json',reject)
    common={json.loads(s)['video'] for s in Path('/workspace/sigmate_training_windows_v2/test_windows.jsonl').read_text().splitlines() if json.loads(s)['exercise']=='push_up'}
    mask=np.array([c['video'] in common for c in ct]);summary.update(test_all_eligible=B.metrics(yt,prob),test_common=B.metrics(yt[mask],prob[mask]),common_original_count=len(common),test_total=len(test),test_rejections=len(reject),test_cohort_reused=True)
    save('push_up_test_predictions.json',[dict(video=c['video'],subject_id=c['subject_id'],view=c['view'],label=c['label'],actual=int(a),predicted=int(p>=.5),probability_good=float(p),common_cohort=bool(k),array_path=c['array_path']) for c,a,p,k in zip(ct,yt,prob,mask)])
    save('results.json',dict(push_up=summary));save('status.json',dict(finished=True));print('V4_FINAL',json.dumps(summary),flush=True)
if __name__=='__main__':main()
