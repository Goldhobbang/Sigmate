from pathlib import Path
import json,hashlib,warnings,time
from collections import defaultdict
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,RobustScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,confusion_matrix
from sigmate_pose_features_v3 import features
warnings.filterwarnings('ignore',category=RuntimeWarning)
ROOT=Path('/workspace/sigmate_models_v3b');ROOT.mkdir(exist_ok=True)
W=Path('/workspace/sigmate_training_windows_v2')
def save(n,obj):(ROOT/n).write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def rows(n):return [json.loads(s) for s in (W/(n+'_windows.jsonl')).read_text().splitlines()]
def metrics(y,p):
    pred=np.asarray(p)>=.5;c=confusion_matrix(y,pred,labels=[0,1]).tolist()
    return dict(count=len(y),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred),confusion_matrix=c,bad_to_good_rate=c[0][1]/max(1,sum(c[0])))
CONFIGS=[dict(name=n,kind=k,subset=s,setting=v) for n,k,s,v in [
 ('phase_rbf_1','rbf','phase',1),('phase_rbf_10','rbf','phase',10),('full_rbf_1','rbf','full',1),
 ('phase_linear','linear','phase',.1),('full_logistic','logistic','full',.1),
 ('phase_forest','forest','phase',8),('full_forest','forest','full',12),('phase_boost','boost','phase',3)]]
def model(config):
    k=config['kind'];v=config['setting'];imp=SimpleImputer(strategy='median',keep_empty_features=True)
    if k=='rbf':return make_pipeline(imp,StandardScaler(),SVC(C=v,gamma='scale',class_weight='balanced',probability=False))
    if k=='linear':return make_pipeline(imp,StandardScaler(),SVC(C=v,kernel='linear',class_weight='balanced'))
    if k=='logistic':return make_pipeline(imp,StandardScaler(),LogisticRegression(C=v,class_weight='balanced',max_iter=2000))
    if k=='forest':return make_pipeline(imp,ExtraTreesClassifier(n_estimators=512,max_depth=v,min_samples_leaf=2,max_features=.6,class_weight='balanced',random_state=17,n_jobs=4))
    return make_pipeline(imp,HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,max_depth=3,min_samples_leaf=12,l2_regularization=10,learning_rate=.05,random_state=17,class_weight='balanced'))
def probability(m,x):
    if hasattr(m,'predict_proba'):return m.predict_proba(x)[:,1]
    d=m.decision_function(x);return 1/(1+np.exp(-np.clip(d,-25,25)))
def cols(c,phase,size):return np.arange(phase if c['subset']=='phase' else size)
def cv(x,y,subjects,config,phase,splits):
    p=np.zeros(len(y));cs=cols(config,phase,x.shape[1])
    for tr,va in splits:
        assert not set(subjects[tr])&set(subjects[va]);m=model(config);m.fit(x[tr][:,cs],y[tr]);p[va]=probability(m,x[va][:,cs])
    return p
def data(rs,ex):
    grouped=defaultdict(list)
    for r in rs:
        if r['exercise']==ex:grouped[r['video']].append(r)
    xx=[];cc=[];names=None;phase=None
    for video,win in sorted(grouped.items()):
        a=win[0];f,current_names,qc=features(a['array_path'],ex,win)
        if names is None:names=current_names
        assert names==current_names, 'Inconsistent feature order'
        xx.append(f);phase=qc['phase_feature_count'];cc.append({k:a[k] for k in ('video','subject_id','view','label','array_path')})
    return np.stack(xx),np.array([c['label']=='good' for c in cc],int),np.array([c['subject_id'] for c in cc]),cc,names,phase

def main():
    dev=rows('train')+rows('validation');folds=json.loads(Path('/workspace/sigmate_quality_comparison_v1/protocol.json').read_text())['subject_folds']
    save('protocol.json',dict(configs=CONFIGS,threshold=.5,selection='pooled participant grouped CV macro F1',nested_validation='3 outer original development folds; 3 inner participant folds',test_cohort_reused=True,labels='original clip labels',no_identity_or_view_features=True,minimum_motion_filter_removed_for_new_features=True))
    trained={};summary={}
    for ex in ('push_up','squat'):
        print('FEATURES',ex,flush=True);x,y,g,clips,names,phase=data(dev,ex)
        np.savez_compressed(ROOT/(ex+'_development_features.npz'),x=x,y=y,subjects=g)
        outer=[(np.flatnonzero(np.array([folds[s] for s in g])!=k),np.flatnonzero(np.array([folds[s] for s in g])==k)) for k in range(3)]
        scores=[];predictions={}
        for cfg in CONFIGS:
            p=cv(x,y,g,cfg,phase,outer);score=metrics(y,p);scores.append(dict(config=cfg,metrics=score));predictions[cfg['name']]=p
            print('CV',ex,cfg['name'],round(score['accuracy'],4),round(score['macro_f1'],4),flush=True)
        chosen=max(scores,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['accuracy']))
        save(ex+'_selection.json',dict(selected=chosen,comparisons=scores))
        # Nested estimates include model selection without looking at outer held-out labels.
        nested=np.zeros(len(y));choices=[]
        for k,(tr,va) in enumerate(outer):
            inner=list(GroupKFold(n_splits=3).split(x[tr],y[tr],g[tr]));inner_scores=[]
            for cfg in CONFIGS:
                p=cv(x[tr],y[tr],g[tr],cfg,phase,inner);inner_scores.append((metrics(y[tr],p)['macro_f1'],cfg))
            best=max(inner_scores,key=lambda a:a[0])[1];cs=cols(best,phase,x.shape[1]);m=model(best);m.fit(x[tr][:,cs],y[tr]);nested[va]=probability(m,x[va][:,cs]);choices.append(best['name'])
            print('NESTED',ex,k,best['name'],metrics(y[va],nested[va])['accuracy'],flush=True)
        cfg=chosen['config'];cs=cols(cfg,phase,x.shape[1]);m=model(cfg);m.fit(x[:,cs],y)
        joblib.dump(m,ROOT/(ex+'.joblib'))
        contract=dict(model_version='quality-v3b-'+ex,exercise=ex,labels=['bad','good'],feature_names=names,selected_columns=cs.tolist(),decision_threshold=.5,uncertainty_margin=.10,required_fps=15,minimum_reliable_frames=29,specific_error_types_trained=False,temporal_error_localization_trained=False,model_file=ex+'.joblib',model_sha256=hashlib.sha256((ROOT/(ex+'.joblib')).read_bytes()).hexdigest())
        save(ex+'_contract.json',contract)
        save(ex+'_oof_predictions.json',[dict(c,actual=int(a),probability_good=float(p),nested_probability_good=float(n)) for c,a,p,n in zip(clips,y,predictions[cfg['name']],nested)])
        summary[ex]=dict(development_clips=len(y),selected=chosen,nested_cv=metrics(y,nested),nested_choices=choices)
        trained[ex]=(m,cs)
        print('FIT_DONE',ex,json.dumps(summary[ex]),flush=True)
    save('selection_frozen.json',summary)
    test=rows('test');assert not {r['subject_id'] for r in dev}&{r['subject_id'] for r in test}
    for ex,(m,cs) in trained.items():
        x,y,g,clips,names,phase=data(test,ex);p=probability(m,x[:,cs]);summary[ex]['test']=metrics(y,p)
        save(ex+'_test_predictions.json',[dict(c,actual=int(a),predicted=int(q>=.5),probability_good=float(q)) for c,a,q in zip(clips,y,p)])
        print('FINAL_TEST',ex,json.dumps(summary[ex]['test']),flush=True)
    save('results.json',summary);save('status.json',dict(finished=True));print('V3_TRAINING_COMPLETE',flush=True)
if __name__=='__main__':main()
