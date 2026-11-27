"""Trainable clip-quality model with portable Torch inference; supplied labels, not fabricated annotations."""
from pathlib import Path
from collections import defaultdict
import csv, hashlib, importlib.util, json, math, time
import numpy as np
import torch
from torch import nn
ROOT=Path('/workspace/sigmate_models_v2')
WINDOWS=Path('/workspace/sigmate_training_windows_v2')
SPEC=importlib.util.spec_from_file_location('quality_reference','/workspace/sigmate_train_quality.py')
B=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(B)


def save_json(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.partial');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def metric(y,p,threshold=.5):
    m=B.metrics(y,(np.asarray(p)>=threshold).astype(int));c=m['confusion_matrix'];m['bad_to_good_rate']=c[0][1]/max(1,sum(c[0]));return m

def angle(w,indices,confidence):
    a,b,c=indices;u=w[:,a]-w[:,b];v=w[:,c]-w[:,b];den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    value=np.arccos(np.clip((u*v).sum(axis=1)/np.maximum(den,1e-8),-1,1))/np.pi
    value[(confidence[:,indices]<.5).any(axis=1)|(den<1e-8)]=np.nan;return value

def make_features(array_path,windows,exercise):
    if exercise not in ('push_up','squat'):raise ValueError('Unsupported exercise')
    with np.load(array_path,allow_pickle=False) as z:
        world=z['world'];confidence=np.minimum(z['visibility'],z['presence']);fps=float(z['fps'])
    if world.ndim!=3 or world.shape[1:]!=(33,3) or abs(fps-15)>1e-4:raise ValueError('Expected 15FPS MediaPipe33 world coordinates')
    selected={}
    for r in windows:
        start,end=int(r['start_frame']),int(r['end_frame_exclusive']);mask=np.asarray(r['valid_frame_mask'],dtype=bool)
        if not 0<=start<end<=len(world) or len(mask)!=end-start:raise ValueError('Invalid window range')
        for i in np.arange(start,end)[mask]:
            side=r['preferred_side'];j=[11,13,15,23] if side=='left' else [12,14,16,24]
            if exercise=='squat':j=[11,23,25,27] if side=='left' else [12,24,26,28]
            score=float(np.nanmean(confidence[i,j]))
            if i not in selected or score>selected[i][0]:selected[int(i)]=(score,side)
    indexes=np.array(sorted(selected),dtype=int)
    if len(indexes)<29:raise ValueError('Insufficient reliable movement frames')
    w=world[indexes].copy();conf=confidence[indexes];norm=B.normalize_world(w)
    if not np.isfinite(norm).all():raise ValueError('Non-finite accepted pose')
    sides=[selected[int(i)][1] for i in indexes];joint=[];channels=[]
    for n,side in enumerate(sides):
        js=([11,13,15,23] if side=='left' else [12,14,16,24]) if exercise=='push_up' else ([11,23,25,27] if side=='left' else [12,24,26,28])
        pts=norm[n,js].copy()
        if side=='right':pts[:,0]*=-1
        joint.append(pts)
    joint=np.clip(np.asarray(joint),-10,10)
    names=[f'joint{j}_{axis}' for j in range(4) for axis in ('x','y','z')]
    channels=[joint.reshape(len(indexes),12)]
    for a in range(4):
        for b in range(a+1,4):channels.append(np.linalg.norm(joint[:,a]-joint[:,b],axis=1)[:,None]);names.append(f'distance_{a}_{b}')
    for ai,(a,b,c) in enumerate([(0,1,2),(1,2,3)] if exercise=='squat' else [(0,1,2),(1,0,3)]):
        u=joint[:,a]-joint[:,b];v=joint[:,c]-joint[:,b];den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        channels.append((np.arccos(np.clip((u*v).sum(axis=1)/np.maximum(den,1e-8),-1,1))/np.pi)[:,None]);names.append('primary_angle_'+str(ai))
    body=[];knee=[];ankle=[];torso=[]
    for n,side in enumerate(sides):
        shoulder,hip,kn,an,toe=(11,23,25,27,31) if side=='left' else (12,24,26,28,32)
        body.append(angle(w[n:n+1],(shoulder,hip,an),conf[n:n+1])[0]);knee.append(angle(w[n:n+1],(hip,kn,an),conf[n:n+1])[0]);ankle.append(angle(w[n:n+1],(kn,an,toe),conf[n:n+1])[0])
        v=w[n,shoulder]-w[n,hip];length=np.linalg.norm(v);value=math.acos(np.clip(abs(v[1])/max(length,1e-8),-1,1))/np.pi
        torso.append(value if min(conf[n,shoulder],conf[n,hip])>=.5 and length>1e-8 else np.nan)
    for name,value in [('body_line',body),('knee_angle',knee),('ankle_angle',ankle),('torso_inclination',torso)]:channels.append(np.asarray(value)[:,None]);names.append(name)
    for name,pair,base in [('knee_ankle_width',(25,26),(27,28)),('knee_hip_width',(25,26),(23,24))]:
        value=np.linalg.norm(w[:,pair[0]]-w[:,pair[1]],axis=1)/np.maximum(np.linalg.norm(w[:,base[0]]-w[:,base[1]],axis=1),1e-5)
        value[(conf[:,list(pair+base)]<.5).any(axis=1)]=np.nan;channels.append(np.clip(value,0,10)[:,None]);names.append(name)
    values=np.concatenate(channels,axis=1);features=[];feature_names=[]
    for c,name in enumerate(names):
        x=values[:,c];finite=np.isfinite(x);v=x[finite]
        stats=[np.nan]*9
        if len(v):
            quant=np.quantile(v,[.05,.25,.5,.75,.95]);stats=list(quant)+[float(v.mean()),float(v.std()),float(quant[-1]-quant[0])]
            adjacent=finite[:-1]&finite[1:]&(np.diff(indexes)==1)
            speed=np.abs(np.diff(x)[adjacent])*15;stats.append(float(np.quantile(speed,.9)) if len(speed) else np.nan)
        features.extend(stats);feature_names.extend(name+'_'+s for s in ('q05','q25','q50','q75','q95','mean','std','span','speed90'))
    return np.asarray(features,dtype=np.float32),feature_names,dict(reliable_frames=len(indexes),windows=len(windows),source_frames=len(world))

class PortableForest(nn.Module):
    def __init__(self,imputer,forest):
        super().__init__();trees=forest.estimators_;n=max(t.tree_.node_count for t in trees);count=len(trees)
        feature=np.zeros((count,n),dtype=np.int64);threshold=np.zeros((count,n),dtype=np.float64);left=np.zeros((count,n),dtype=np.int64);right=left.copy();probs=np.zeros((count,n,2),dtype=np.float32)
        for i,t in enumerate(trees):
            q=t.tree_;m=q.node_count;feature[i,:m]=np.maximum(q.feature,0);threshold[i,:m]=q.threshold;left[i,:m]=q.children_left;right[i,:m]=q.children_right
            value=q.value[:,0,:];probs[i,:m]=value/np.maximum(value.sum(axis=1,keepdims=True),1e-12)
        self.register_buffer('median',torch.tensor(imputer.statistics_,dtype=torch.float32));self.register_buffer('indicators',torch.tensor(imputer.indicator_.features_,dtype=torch.long))
        for name,arr in [('feature',feature),('threshold',threshold),('left',left),('right',right),('probs',probs)]:self.register_buffer(name,torch.from_numpy(arr))
        self.register_buffer('tree_ids',torch.arange(count,dtype=torch.long)[None,:]);self.depth=max(t.tree_.max_depth for t in trees)+1
    def forward(self,x):
        missing=torch.isnan(x);x=torch.where(missing,self.median[None,:],x);x=torch.cat([x,missing.index_select(1,self.indicators).to(x.dtype)],dim=1)
        ids=self.tree_ids.expand(x.size(0),-1);node=torch.zeros_like(ids)
        for _ in range(self.depth):
            f=self.feature[ids,node];value=x.gather(1,f);a=self.left[ids,node];b=self.right[ids,node]
            nxt=torch.where(value.to(torch.float64)<=self.threshold[ids,node],a,b);node=torch.where(a<0,node,nxt)
        return self.probs[ids,node].mean(dim=1)

def group_features(rows,exercise):
    grouped=defaultdict(list)
    for r in rows:
        if r['exercise']==exercise:grouped[r['video']].append(r)
    clips=[];x=[];names=None
    for video,windows in sorted(grouped.items()):
        assert len({w['label'] for w in windows})==1
        feature,names,qc=make_features(windows[0]['array_path'],windows,exercise);x.append(feature)
        clips.append(dict(video=video,subject_id=windows[0]['subject_id'],view=windows[0]['view'],label=windows[0]['label'],array_path=windows[0]['array_path'],qc=qc))
    return np.stack(x),np.array([B.LABELS.index(r['label']) for r in clips]),clips,names

def train():
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import ExtraTreesClassifier
    import sklearn
    ROOT.mkdir(exist_ok=True);torch.set_num_threads(4)
    status=ROOT/'status.json'
    if status.exists() and json.loads(status.read_text()).get('finished'):print('ALREADY_TRAINED');return
    development=[r for split in ('train','validation') for r in read_rows(WINDOWS/(split+'_windows.jsonl'))]
    folds=json.loads(Path('/workspace/sigmate_quality_comparison_v1/protocol.json').read_text())['subject_folds']
    configs=[dict(name=f'{variant}_depth{depth}',variant=variant,depth=depth) for variant in ('geometry','mixed') for depth in (4,8)]
    hashes={n:sha(WINDOWS/(n+'_windows.jsonl')) for n in ('train','validation','test')}
    save_json(ROOT/'protocol.json',dict(label_source='original supplied clip good/bad',human_review_required_before_training=False,manual_review_completed=False,folds=folds,configs=configs,trees=512,seed=7,feature_scope='whole clip summary over previously accepted pose windows',no_window_error_labels_inferred=True,subject_split='development participants vs original test',test_caveat='Original test cohort has been evaluated previously; final figures are reused-cohort descriptive results',source_hashes=hashes))
    trained={};summary={}
    for exercise in ('push_up','squat'):
        print('FEATURES',exercise,flush=True);x,y,clips,names=group_features(development,exercise)
        group=np.array([int(folds[c['subject_id']]) for c in clips]);assert len(set(group))==3
        comparisons=[];predictions={};columns={}
        def fit(config,xx,yy):
            model=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('forest',ExtraTreesClassifier(n_estimators=512,max_depth=config['depth'],min_samples_leaf=3,max_features=.6,class_weight='balanced',random_state=7,n_jobs=4))]);model.fit(xx,yy);return model
        for config in configs:
            cols=np.arange(108,len(names)) if config['variant']=='geometry' else np.arange(len(names));columns[config['name']]=cols
            oof=np.zeros(len(y));fold_scores=[]
            for fold in range(3):
                train_mask=group!=fold;val_mask=~train_mask;assert not set(np.array([c['subject_id'] for c in clips])[train_mask])&set(np.array([c['subject_id'] for c in clips])[val_mask])
                model=fit(config,x[train_mask][:,cols],y[train_mask]);oof[val_mask]=model.predict_proba(x[val_mask][:,cols])[:,1];fold_scores.append(metric(y[val_mask],oof[val_mask]))
            thresholds=[.5,.35,.65];threshold=max(thresholds,key=lambda t:(metric(y,oof,t)['macro_f1'],-abs(t-.5)))
            score=metric(y,oof,threshold);comparisons.append(dict(config=config,threshold=threshold,pooled_oof=score,folds=fold_scores));predictions[config['name']]=oof
            print('CV',exercise,config['name'],round(score['macro_f1'],4),flush=True)
        best=max(comparisons,key=lambda r:(r['pooled_oof']['macro_f1'],-abs(r['threshold']-.5),-r['config']['depth']));config=best['config'];cols=columns[config['name']]
        save_json(ROOT/(exercise+'_selection.json'),dict(selected=best,comparisons=comparisons,selected_before_test_inference=True))
        model=fit(config,x[:,cols],y);portable=PortableForest(model.named_steps['impute'],model.named_steps['forest']).eval()
        tensor=torch.from_numpy(x[:,cols]);expected=model.predict_proba(x[:,cols]);actual=portable(tensor).detach().numpy();np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-6)
        scripted=torch.jit.trace(portable,tensor[:2],check_inputs=[(tensor[:1],),(tensor[:5],)]);path=ROOT/(exercise+'.torchscript.pt');scripted.save(str(path));loaded=torch.jit.load(str(path));np.testing.assert_allclose(loaded(tensor).detach().numpy(),expected,atol=2e-6,rtol=2e-6)
        export=dict(schema_version='sigmate-quality-v2',model_version='quality-forest-'+exercise+'-v2',exercise=exercise,task='clip_quality',labels=['bad','good'],label_source='supplied_dataset_clip_labels',feature_names=names,selected_columns=cols.tolist(),decision_threshold=best['threshold'],uncertainty_margin=.10,required_fps=15,joint_order='MediaPipe33',minimum_reliable_frames=29,temporal_error_localization_trained=False,specific_error_types_trained=False,model_file=path.name,model_sha256=sha(path),selection_metric=best['pooled_oof'],clinical_validation=False)
        save_json(ROOT/(exercise+'_contract.json'),export)
        save_json(ROOT/(exercise+'_oof_predictions.json'),[dict(c,probability_good=float(p),actual=int(a),fold=int(g)) for c,p,a,g in zip(clips,predictions[config['name']],y,group)])
        trained[exercise]=(model,loaded,cols,export);summary[exercise]=dict(development_clips=len(clips),selected_config=config,oof=best['pooled_oof'],threshold=best['threshold'],portable_export_verified=True)
        print('MODEL_EXPORTED',exercise,flush=True)
    save_json(ROOT/'selection_frozen.json',summary)
    testing=read_rows(WINDOWS/'test_windows.jsonl');test_subjects={r['subject_id'] for r in testing};assert not test_subjects&{r['subject_id'] for r in development}
    for exercise,(model,loaded,cols,contract) in trained.items():
        x,y,clips,names=group_features(testing,exercise);p=loaded(torch.from_numpy(x[:,cols])).detach().numpy()[:,1];np.testing.assert_allclose(p,model.predict_proba(x[:,cols])[:,1],atol=2e-6,rtol=2e-6)
        metrics=metric(y,p,contract['decision_threshold']);confident=abs(p-contract['decision_threshold'])>=.10
        selective=metric(y[confident],p[confident],contract['decision_threshold']) if confident.any() else None
        views={v:metric(y[np.array([c['view']==v for c in clips])],p[np.array([c['view']==v for c in clips])],contract['decision_threshold']) for v in sorted({c['view'] for c in clips})}
        summary[exercise].update(test=metrics,test_by_view=views,selective_coverage=float(confident.mean()),selective_metrics=selective,test_subjects=sorted(test_subjects),test_cohort_reused=True)
        save_json(ROOT/(exercise+'_test_predictions.json'),[dict(c,probability_good=float(prob),actual=int(label),predicted=int(prob>=contract['decision_threshold']),abstained=not bool(keep)) for c,prob,label,keep in zip(clips,p,y,confident)])
        print('FINAL_TEST',exercise,json.dumps(metrics),flush=True)
    for n,h in hashes.items():assert sha(WINDOWS/(n+'_windows.jsonl'))==h
    save_json(ROOT/'results.json',summary);save_json(ROOT/'environment.json',dict(numpy=np.__version__,torch=str(torch.__version__),sklearn=sklearn.__version__))
    save_json(status,dict(finished=True,models=list(trained),source_hashes=hashes,manual_review_completed=False,trained_from_original_labels=True,portable_reload_verified=True))
    print('SIGMATE_MODELS_V2_COMPLETE',flush=True)
if __name__=='__main__':train()
