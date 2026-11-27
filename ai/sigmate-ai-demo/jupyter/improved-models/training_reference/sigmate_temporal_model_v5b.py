from pathlib import Path
import json,hashlib,random,warnings
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sigmate_sequence_features_v5 import sequence
from sigmate_quality_model_v3 import metrics
warnings.filterwarnings('ignore',category=RuntimeWarning)
R=Path('/workspace/sigmate_models_v5b');R.mkdir(exist_ok=True)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(4)
EPOCHS=[20,40,60];SEEDS=[17,29]
def save(n,v):(R/n).write_text(json.dumps(v,indent=2,ensure_ascii=False))
def feature(path):
    channels,index,names=sequence(path,'push_up');grid=np.linspace(index[0],index[-1],128)
    out=np.full((len(names),128),np.nan,np.float32)
    for k in range(len(names)):
        mask=np.isfinite(channels[:,k])
        if mask.sum()>=5:out[k]=np.interp(grid,index[mask],channels[mask,k])
    return out,names
class Residual(nn.Module):
    def __init__(self,dilation):
        super().__init__();self.body=nn.Sequential(nn.Conv1d(32,32,5,padding=2*dilation,dilation=dilation),nn.GroupNorm(4,32),nn.GELU(),nn.Dropout(.3),nn.Conv1d(32,32,3,padding=dilation,dilation=dilation),nn.GroupNorm(4,32),nn.GELU())
    def forward(self,x):return x+self.body(x)
class Net(nn.Module):
    def __init__(self,x):
        super().__init__();flat=x.transpose(1,0,2).reshape(x.shape[1],-1)
        med=np.nanmedian(flat,axis=1);med=np.nan_to_num(med);filled=np.where(np.isfinite(flat),flat,med[:,None]);mu=filled.mean(axis=1);sd=np.maximum(filled.std(axis=1),.05)
        self.register_buffer('median',torch.tensor(med)[None,:,None]);self.register_buffer('mu',torch.tensor(mu)[None,:,None]);self.register_buffer('sd',torch.tensor(sd)[None,:,None])
        self.encoder=nn.Sequential(nn.Conv1d(x.shape[1]*2,32,1),nn.GELU(),Residual(1),Residual(2),Residual(4))
        self.head=nn.Sequential(nn.Dropout(.4),nn.Linear(64,2))
    def forward(self,x):
        missing=~torch.isfinite(x);x=torch.where(missing,self.median,x);x=torch.clamp((x-self.mu)/self.sd,-6,6)
        if self.training:
            x=x+torch.randn_like(x)*.035
            shift=int(torch.randint(-15,16,(1,)).item())
            x=torch.roll(x,shift,dims=2)
            missing=torch.roll(missing,shift,dims=2)
        x=torch.cat([x,missing.to(x.dtype)],dim=1);h=self.encoder(x);return self.head(torch.cat([h.mean(dim=2),h.amax(dim=2)],dim=1))
class Ensemble(nn.Module):
    def __init__(self,models):super().__init__();self.models=nn.ModuleList(models)
    def forward(self,x):return torch.stack([torch.softmax(m(x),dim=1) for m in self.models]).mean(dim=0)
def fit(x,y,seed,validation=None,epochs=60):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=Net(x).to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.03)
    weights=torch.tensor([len(y)/(2*max(1,(y==k).sum())) for k in range(2)],dtype=torch.float32,device=DEVICE)
    xx=torch.from_numpy(x).to(DEVICE);yy=torch.tensor(y,device=DEVICE);records={}
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(y),device=DEVICE)
        for batch in order.split(16):
            opt.zero_grad();out=model(xx[batch]);loss=F.cross_entropy(out,yy[batch],weight=weights,label_smoothing=.05);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if validation is not None and epoch in EPOCHS:
            model.eval()
            with torch.no_grad():records[epoch]=torch.softmax(model(torch.from_numpy(validation).to(DEVICE)),dim=1)[:,1].cpu().numpy()
    return model.cpu().eval(),records

def main():
    save('protocol.json',dict(model='Small dilated TCN clip-level multiple-instance pooling',seeds=SEEDS,epochs=EPOCHS,selection='development participant grouped macro F1',pose='full-exercise-actor-v4',weak_clip_labels=True,whole_clip_loss=True,test_cohort_reused=True,augmentation='small feature noise and temporal shift; no labels inferred per frame',no_nested_cv_claim=True))
    rows=[json.loads(s) for s in Path('/workspace/sigmate_preprocessed_v4/manifest_quality.jsonl').read_text().splitlines()];dev=[];x=[];rejected=[]
    for row in sorted(rows,key=lambda a:a['video']):
        if row['split']=='test':continue
        try:f,names=feature(row['array_path'])
        except ValueError:rejected.append(row['video']);continue
        dev.append(row);x.append(f)
    x=np.stack(x);y=np.array([r['label']=='good' for r in dev],int);g=np.array([r['subject_id'] for r in dev]);folds=json.loads(Path('/workspace/sigmate_quality_comparison_v1/protocol.json').read_text())['subject_folds']
    oof={e:np.zeros(len(y)) for e in EPOCHS}
    for fold in range(3):
        tr=np.array([folds[s]!=fold for s in g]);va=~tr;assert not set(g[tr])&set(g[va])
        for seed in SEEDS:
            _,record=fit(x[tr],y[tr],seed,x[va])
            for epoch,p in record.items():oof[epoch][va]+=p/len(SEEDS)
            print('TEMPORAL_FOLD',fold,'SEED',seed,flush=True)
    comparisons={str(e):metrics(y,p) for e,p in oof.items()};chosen=max(EPOCHS,key=lambda e:(comparisons[str(e)]['macro_f1'],-e));save('selection_frozen.json',dict(epoch=chosen,comparisons=comparisons));print('TEMPORAL_CV',json.dumps(comparisons),flush=True)
    models=[]
    for seed in SEEDS:
        m,_=fit(x,y,seed,epochs=chosen);models.append(m);print('TEMPORAL_FINAL_FIT',seed,flush=True)
    ensemble=Ensemble(models).eval();tensor=torch.from_numpy(x[:2]);traced=torch.jit.trace(ensemble,tensor,check_inputs=[(torch.from_numpy(x[:1]),),(torch.from_numpy(x[:5]),)])
    traced.save(str(R/'push_up.torchscript.pt'));loaded=torch.jit.load(str(R/'push_up.torchscript.pt'))
    np.testing.assert_allclose(loaded(torch.from_numpy(x)).detach().numpy(),ensemble(torch.from_numpy(x)).detach().numpy(),atol=2e-6)
    save('push_up_contract.json',dict(model_version='quality-temporal-v5b-push-up',exercise='push_up',labels=['bad','good'],feature_names=names,feature_extractor='v5',decision_threshold=.5,uncertainty_margin=.10,model_file='push_up.torchscript.pt',model_sha256=hashlib.sha256((R/'push_up.torchscript.pt').read_bytes()).hexdigest(),pose_model='pose_landmarker_full.task',pose_selection='full-exercise-actor-v4',score_semantics='uncalibrated_softmax_ensemble',specific_error_types_trained=False,temporal_error_localization_trained=False))
    save('push_up_oof_predictions.json',[dict(video=r['video'],subject_id=r['subject_id'],actual=int(a),probability_good=float(p)) for r,a,p in zip(dev,y,oof[chosen])])
    ct=[];xt=[]
    for row in sorted(rows,key=lambda a:a['video']):
        if row['split']!='test':continue
        try:f,_=feature(row['array_path'])
        except ValueError:continue
        ct.append(row);xt.append(f)
    yt=np.array([r['label']=='good' for r in ct],int);prob=loaded(torch.from_numpy(np.stack(xt))).detach().numpy()[:,1]
    common={json.loads(s)['video'] for s in Path('/workspace/sigmate_training_windows_v2/test_windows.jsonl').read_text().splitlines() if json.loads(s)['exercise']=='push_up'};mask=np.array([r['video'] in common for r in ct])
    results=dict(development_clips=len(dev),selected_epoch=chosen,oof=comparisons[str(chosen)],test_common=metrics(yt[mask],prob[mask]),test_all_eligible=metrics(yt,prob),test_cohort_reused=True)
    save('results.json',dict(push_up=results));save('push_up_test_predictions.json',[dict(video=r['video'],subject_id=r['subject_id'],label=r['label'],actual=int(a),predicted=int(p>=.5),probability_good=float(p),common_cohort=bool(k),array_path=r['array_path']) for r,a,p,k in zip(ct,yt,prob,mask)])
    save('status.json',dict(finished=True));print('TEMPORAL_FINAL',json.dumps(results),flush=True)
if __name__=='__main__':main()
