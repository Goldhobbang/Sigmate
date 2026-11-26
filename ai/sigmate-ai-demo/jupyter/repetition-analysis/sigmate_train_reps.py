from pathlib import Path
import argparse,hashlib,json,time,warnings
import numpy as np,joblib
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score,confusion_matrix
from sigmate_rep_features import analyze_pose,REP_NAMES,CONTRACT
from sigmate_rep_models import create_model
warnings.filterwarnings('ignore',category=RuntimeWarning)
warnings.filterwarnings('ignore',category=FutureWarning)
FOLDS={'009':0,'024':1,'020':2,'018':0,'015':1,'017':2,'026':0,'008':1,'022':2,'023':0,'019':1,'010':2,'001':0,'012':1,'007':2,'004':0,'003':1,'002':2,'016':0,'006':1,'014':2}
CONFIGS=[dict(source=s,kind=k,name=s+'_'+k) for s in ('lite','full') for k in ('svm','logistic','mil_0.03','mil_0.3')]

def metric(y,p):
    p=np.asarray(p);pred=np.where(np.isfinite(p),(p>=.5).astype(int),-1);valid=pred>=0
    return dict(count=len(y),classified=int(valid.sum()),unavailable=int((~valid).sum()),accuracy=float((pred==y).mean()),macro_f1=float(f1_score(y,pred,labels=[0,1],average='macro',zero_division=0)),confusion_matrix=confusion_matrix(y[valid],pred[valid],labels=[0,1]).tolist(),label_order=['bad','good'],unavailable_by_label=[int(((~valid)&(y==k)).sum()) for k in (0,1)])

def train(inputs,output):
    start=time.time();output.mkdir(parents=True,exist_ok=True)
    def save(name,obj):(output/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    source_meta=json.loads((inputs/'manifest.json').read_text())
    rows=sorted([r for r in source_meta if r['source']=='lite'],key=lambda r:r['video'])
    subjects=np.array([r['subject_id'] for r in rows]);y=np.array([r['label']=='good' for r in rows],int)
    dev=np.flatnonzero([r['split']!='test' for r in rows]);test=np.flatnonzero([r['split']=='test' for r in rows])
    assert not set(subjects[dev])&set(subjects[test])
    original=Path('/workspace/sigmate_quality_comparison_v1/protocol.json')
    if original.exists():assert FOLDS==json.loads(original.read_text())['subject_folds']
    save('protocol.json',dict(configs=CONFIGS,segmentation=CONTRACT,rep_feature_names=REP_NAMES,labels='original video labels; no repetition labels invented',participant_folds=FOLDS,development_clips=len(dev),test_clips=len(test),selection='participant grouped development macro F1',threshold=.5,test_cohort_reused=True,per_rep_form_accuracy_not_measured=True))
    bags={};details={};input_hashes={}
    for source in ('lite','full'):
        bags[source]=[];details[source]=[]
        for r in rows:
            path=inputs/'poses'/source/Path(r['array_path']).name
            x,q=analyze_pose(path);bags[source].append(x);details[source].append(q);input_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        save(source+'_rep_measurements.json',[dict(video=r['video'],subject_id=r['subject_id'],split=r['split'],**q) for r,q in zip(rows,details[source])])
    save('input_hashes.json',input_hashes)
    fold=np.array([FOLDS[s] for s in subjects[dev]])
    outer=[(dev[fold!=k],dev[fold==k]) for k in range(3)]
    def fit_predict(cfg,tr,va):
        data=bags[cfg['source']];tr=[int(i) for i in tr if len(data[i])];usable=[int(i) for i in va if len(data[i])]
        assert not set(subjects[tr])&set(subjects[va]);m=create_model(cfg['kind']);m.fit([data[i] for i in tr],y[tr])
        p=np.full(len(rows),np.nan)
        if usable:p[usable]=m.predict_good([data[i] for i in usable])
        return m,p
    comparisons=[];predictions={}
    for cfg in CONFIGS:
        p=np.full(len(rows),np.nan)
        for tr,va in outer:_,q=fit_predict(cfg,tr,va);p[va]=q[va]
        m=metric(y[dev],p[dev]);comparisons.append(dict(config=cfg,oof=m));predictions[cfg['name']]=p
        print('REP_CV',cfg['name'],json.dumps(m),flush=True)
    def rank(row):return (row['oof']['macro_f1'],row['oof']['accuracy'],-CONFIGS.index(row['config']))
    best=max(comparisons,key=rank);save('selection.json',dict(selected=best,comparisons=comparisons))
    nested=np.full(len(rows),np.nan);choices=[]
    for k,(tr,va) in enumerate(outer):
        inner=[(tr[a],tr[b]) for a,b in GroupKFold(3).split(tr,y[tr],subjects[tr])];scores=[]
        for cfg in CONFIGS:
            p=np.full(len(rows),np.nan)
            for a,b in inner:_,q=fit_predict(cfg,a,b);p[b]=q[b]
            scores.append(dict(config=cfg,oof=metric(y[tr],p[tr])))
        choice=max(scores,key=rank)['config'];_,p=fit_predict(choice,tr,va);nested[va]=p[va];choices.append(choice)
        print('REP_NESTED',k,choice['name'],json.dumps(metric(y[va],p[va])),flush=True)
    cfg=best['config'];model,_=fit_predict(cfg,dev,[]);joblib.dump(model,output/'pushup_repetitions.joblib')
    model_sha=hashlib.sha256((output/'pushup_repetitions.joblib').read_bytes()).hexdigest()
    summary=dict(development_videos=len(dev),development_subjects=len(set(subjects[dev])),selected=best,nested_cv=metric(y[dev],nested[dev]),nested_choices=choices)
    save('selection_frozen.json',summary)
    pose=Path('/workspace')/('pose_landmarker_'+cfg['source']+'.task')
    contract=dict(schema='sigmate-pushup-repetitions-v2',model_version='pushup-repetitions-v2',exercise='push_up',view='side',model_file='pushup_repetitions.joblib',model_sha256=model_sha,pose_source=cfg['source'],pose_model=pose.name,pose_model_sha256=hashlib.sha256(pose.read_bytes()).hexdigest() if pose.exists() else None,rep_feature_names=REP_NAMES,segmentation=CONTRACT,model_kind=cfg['kind'],decision_threshold=.5,uncertainty_margin=.1,label_scope='clip',repetition_labels_available=False,specific_error_types_trained=False)
    save('contract.json',contract)
    # Freeze the feature and model configuration before accessing test outcomes.
    data=bags[cfg['source']];p=np.full(len(rows),np.nan);usable=[int(i) for i in test if len(data[i])]
    if usable:p[usable]=model.predict_good([data[i] for i in usable])
    summary.update(test=metric(y[test],p[test]),previous_side_test=json.loads((inputs/'results.json').read_text())['test'],test_cohort_reused=True,seconds=time.time()-start)
    save('results.json',summary)
    save('test_predictions.json',[dict(video=rows[i]['video'],subject_id=subjects[i],actual=int(y[i]),predicted=None if not np.isfinite(p[i]) else int(p[i]>=.5),score_good=None if not np.isfinite(p[i]) else float(p[i]),repetitions=len(data[i]),array_path=str(inputs/'poses'/cfg['source']/Path(rows[i]['array_path']).name)) for i in test])
    selected_oof=predictions[cfg['name']]
    save('development_predictions.json',[dict(video=rows[i]['video'],subject_id=subjects[i],actual=int(y[i]),score_good=None if not np.isfinite(selected_oof[i]) else float(selected_oof[i]),nested_score_good=None if not np.isfinite(nested[i]) else float(nested[i])) for i in dev])
    for path,h in input_hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    save('status.json',dict(finished=True));print('REP_TRAINING_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inputs',type=Path,default=Path('/workspace/sigmate_pushup_side_v1'));parser.add_argument('--output',type=Path,default=Path('/workspace/sigmate_pushup_rep_v2'));args=parser.parse_args();train(args.inputs,args.output)
