"""Five bounded validation-selected rounds with participant-disjoint test."""
import json,sys,time,copy,os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score,classification_report,confusion_matrix
from .data import ROOT,guard
from .inference import VIEWS,pooled,quality_probability,view_probability
from sigmate_ai.coach.reference import save_json
# Every optional GPU/compiler/model cache remains inside the authorized root.
for key,name in [('CUDA_CACHE_PATH','cuda'),('TORCH_HOME','torch'),('TRITON_CACHE_DIR','triton')]:
    target=ROOT/'cache'/name
    target.mkdir(parents=True,exist_ok=True)
    os.environ[key]=str(target)
# Read the existing system torch installation. No system installation/mutation.
sys.path.append('/usr/local/lib/python3.12/dist-packages')
import torch
from torch import nn
torch.set_num_threads(4)
SEED=20261129
ROUNDS=[
 {'round':1,'change':'Feature LogReg baseline','kind':'linear','noise':False,'consistency':False,'warp':False},
 {'round':2,'change':'OOF suspected-label downweight only','kind':'linear','noise':True,'consistency':False,'warp':False},
 {'round':3,'change':'Tiny 1D CNN instead of LogReg only','kind':'cnn','noise':True,'consistency':False,'warp':False},
 {'round':4,'change':'Unlabelled MM-Fit 3D projection consistency only','kind':'cnn','noise':True,'consistency':True,'warp':False},
 {'round':5,'change':'Temporal warp augmentation only','kind':'cnn','noise':True,'consistency':True,'warp':True},
]
def standardizer(a):
    mu=np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in a.T])
    sd=np.array([np.std(c[np.isfinite(c)]) if np.isfinite(c).any() else 1 for c in a.T])
    sd=np.maximum(sd,.02)
    return mu,sd
def normalize(a,mu,sd):return np.nan_to_num((a-mu)/sd,nan=0,posinf=0,neginf=0).clip(-15,15)
def load():
    root=ROOT/'data/mendeley'
    rows=json.loads((root/'repetitions.json').read_text())
    for r in rows:
        with np.load(root/'reps'/r['file'],allow_pickle=False) as f:r['x']=f['x'];r['pose']=f['pose']
    # Fixed seeded participant split, all available view/label cells are audited.
    subjects=sorted({r['subject'] for r in rows});rng=np.random.default_rng(SEED)
    ntest=max(3,round(len(subjects)*.2));nval=max(3,round(len(subjects)*.2))
    clips={r['clip']:(r['subject'],r['exercise'],r['view'],r['label']) for r in rows}
    cells=sorted({(v[1],v[2],v[3]) for v in clips.values()})
    best=None
    for attempt in range(200):
        order=rng.permutation(subjects).tolist()
        candidate={'test':sorted(order[:ntest]),'validation':sorted(order[ntest:ntest+nval]),
                   'train':sorted(order[ntest+nval:])}
        score=0.;missing=False
        for key,members in candidate.items():
            fraction=len(members)/len(subjects)
            for cell in cells:
                total=sum(v[1:]==cell for v in clips.values())
                actual=sum(v[0] in members and v[1:]==cell for v in clips.values())
                if actual==0:missing=True
                score+=((actual-total*fraction)/max(total*fraction,1))**2
        if not missing and (best is None or score<best[0]):best=(score,candidate)
    if best is None:raise ValueError('cannot stratify participant holdout across exercise/view/quality cells')
    split=best[1]
    if len(split['train'])<6:raise ValueError('too few reliable training participants')
    for r in rows:r['split']=next(k for k,v in split.items() if r['subject'] in v)
    return rows,split
def arrays(rows):
    x=np.array([r['x'] for r in rows],np.float32)
    y=np.array([r['label'] for r in rows]);view=np.array([VIEWS.index(r['view']) for r in rows])
    p=np.array([pooled(v) for v in x]);features=np.c_[p,np.eye(3)[view]]
    return x,y,view,features
def linear_fit(a,y,weight=None):
    mu,sd=standardizer(a);z=normalize(a,mu,sd)
    m=LogisticRegression(C=.2,max_iter=1500,class_weight='balanced',random_state=SEED)
    m.fit(z,y,sample_weight=weight)
    return {'kind':'linear','mean':mu,'scale':sd,'coef':m.coef_[0],'intercept':float(m.intercept_[0])}
def view_fit(rows):
    x,y,v,f=arrays(rows);p=f[:,:-3]
    mu,sd=standardizer(p)
    m=LogisticRegression(C=.2,max_iter=1500,class_weight='balanced',random_state=SEED).fit(normalize(p,mu,sd),v)
    if list(m.classes_)!=[0,1,2]:raise ValueError('training view missing')
    return {'mean':mu,'scale':sd,'coef':m.coef_,'intercept':m.intercept_}
def oof_weights(rows):
    x,y,v,a=arrays(rows);g=np.array([r['subject'] for r in rows]);oof=np.zeros(len(rows))
    for train,valid in GroupKFold(4).split(a,y,g):
        m=linear_fit(a[train],y[train])
        for i in valid:oof[i]=quality_probability(x[i],v[i],m)
    confidence=np.where(y==1,oof,1-oof)
    suspected=confidence<.20
    weights=np.where(suspected,.3,1.)
    audit=[{'clip':r['clip'],'rep_index':r['rep_index'],'subject':r['subject'],
        'original_label':r['original_label'],'oof_bad_probability':float(oof[i]),
        'suspected_label':bool(suspected[i]),'sample_weight':float(weights[i])}
           for i,r in enumerate(rows)]
    return weights,audit
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__();self.conv1=nn.Conv1d(35,16,5,padding=2);self.conv2=nn.Conv1d(16,16,3,padding=1)
        self.fc=nn.Linear(19,2)
    def forward(self,x,view):
        h=torch.relu(self.conv1(x.transpose(1,2)))
        h=torch.relu(self.conv2(h)).mean(-1)
        return self.fc(torch.cat([h,view],-1))
def cnn_fit(rows,val,weights,config,projection_pairs):
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    x,y,view,_=arrays(rows);vx,vy,vv,_=arrays(val)
    mu,sd=standardizer(x.reshape(-1,35))
    z=normalize(x,mu,sd).astype(np.float32);vz=normalize(vx,mu,sd).astype(np.float32)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=TinyCNN().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    xt=torch.tensor(z,device=device);yt=torch.tensor(y,device=device);vt=torch.eye(3,device=device)[view]
    frequency=np.bincount(y,minlength=2)
    balanced=np.array([len(y)/(2*max(int(frequency[label]),1)) for label in y])
    wt=torch.tensor(weights*balanced,dtype=torch.float32,device=device)
    vxt=torch.tensor(vz,device=device);vvt=torch.eye(3,device=device)[vv]
    best_state=None;best_f1=-1;stale=0
    for epoch in range(90):
        model.train()
        for batch in np.array_split(rng.permutation(len(rows)),max(1,(len(rows)+63)//64)):
            if not len(batch):continue
            xb=xt[batch]
            if config['warp']:
                # Global speed change of the middle phase, interpolated back to 48.
                exponent=float(rng.uniform(.8,1.25));grid=np.linspace(0,1,48)**exponent
                warped=np.array([np.stack([np.interp(grid,np.linspace(0,1,48),col) for col in a.T],1)
                                 for a in z[batch]],np.float32)
                xb=torch.tensor(warped,device=device)
            logits=model(xb,vt[batch]);losses=nn.functional.cross_entropy(logits,yt[batch],reduction='none')
            loss=(losses*wt[batch]).mean()
            if config['consistency'] and len(projection_pairs):
                ids=rng.choice(len(projection_pairs),min(16,len(projection_pairs)),replace=False)
                pair=projection_pairs[ids];p=normalize(pair,mu,sd).astype(np.float32)
                a=torch.tensor(p[:,0],device=device);b=torch.tensor(p[:,1],device=device)
                u=torch.full((len(ids),3),1/3,device=device)
                pa=torch.softmax(model(a,u),-1);pb=torch.softmax(model(b,u),-1)
                loss=loss+.15*((pa-pb)**2).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step()
        model.eval()
        with torch.no_grad():pred=model(vxt,vvt).argmax(-1).cpu().numpy()
        score=f1_score(vy,pred,average='macro',zero_division=0)
        if score>best_f1+.001:best_f1=score;best_state=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if stale>=18:break
    model.load_state_dict(best_state);model=model.cpu().eval()
    result={'kind':'cnn','mean':mu,'scale':sd,'epochs':epoch+1,'training_device':device}
    for name,param in model.state_dict().items():result[name.replace('.','_')]=param.numpy()
    # Exact same padding, ReLU and global average used by portable inference.
    sample=val[0]
    with torch.no_grad():native=float(torch.softmax(model(torch.tensor(vz[:1]),torch.eye(3)[vv[:1]]),-1)[0,1])
    portable=quality_probability(sample['x'],VIEWS.index(sample['view']),result)
    if abs(native-portable)>1e-5:raise ValueError('portable CNN mismatch')
    return result
def projections():
    from sigmate_ai.coach.train import load_sets,SPLIT
    from sigmate_ai.coach.geometry import rep_windows,resample,dtw_features
    sets,_=load_sets(ROOT/'data/mmfit');rng=np.random.default_rng(SEED);pairs={"push_up":[],"squat":[]}
    # Only original MM-Fit training subjects; no Mendeley quality labels invented.
    for s in sets:
        if s['split']!='train':continue
        windows,_=rep_windows(s['pose3'],s['exercise'])
        for a,b in windows[:2]:
            p=resample(s['pose3'][a:b],48)
            variants=[]
            for _ in range(2):
                theta=rng.uniform(-np.pi,np.pi)
                horizontal=np.cos(theta)*p[:,:,0]+np.sin(theta)*p[:,:,2]
                q=np.stack([horizontal,-p[:,:,1]],-1)
                variants.append(dtw_features(q))
            pairs[s["exercise"]].append(variants)
    return {e:np.asarray(p,np.float32) for e,p in pairs.items()}
def report(rows,models):
    output={}
    for e in ['push_up','squat']:
        group=[r for r in rows if r['exercise']==e]
        y=np.array([r['label'] for r in group]);known=[];auto=[];detected_views=[]
        for r in group:
            m=models[e];vi=VIEWS.index(r['view'])
            known.append(quality_probability(r['x'],vi,m['quality_model']))
            av=int(np.argmax(view_probability(r['x'],m['view_model'])))
            auto.append(quality_probability(r['x'],av,m['quality_model']));detected_views.append(av)
        known=np.array(known);auto=np.array(auto)
        output[e]={'reps':len(group),'macro_f1':f1_score(y,known>=.5,average='macro',zero_division=0),
                   'auto_view_macro_f1':f1_score(y,auto>=.5,average='macro',zero_division=0),
                   'confusion_matrix':confusion_matrix(y,known>=.5,labels=[0,1]),
                   'views':{}}
        clip_names=sorted({r['clip'] for r in group})
        clip_indices=[[i for i,r in enumerate(group) if r['clip']==name] for name in clip_names]
        clip_y=np.array([y[ix[0]] for ix in clip_indices])
        clip_known=np.array([known[ix].mean() for ix in clip_indices])
        clip_auto=np.array([auto[ix].mean() for ix in clip_indices])
        output[e]['clip_macro_f1']=f1_score(clip_y,clip_known>=.5,average='macro',zero_division=0)
        output[e]['auto_view_clip_macro_f1']=f1_score(clip_y,clip_auto>=.5,average='macro',zero_division=0)
        output[e]['view_accuracy']=float(np.mean(np.array(detected_views)==np.array([VIEWS.index(r['view']) for r in group])))
        for view in VIEWS:
            mask=np.array([r['view']==view for r in group])
            output[e]['views'][view]={'reps':int(mask.sum()),
                'macro_f1':f1_score(y[mask],known[mask]>=.5,average='macro',zero_division=0) if mask.any() else None,
                'auto_view_macro_f1':f1_score(y[mask],auto[mask]>=.5,average='macro',zero_division=0) if mask.any() else None}
    output['mean_macro_f1']=float(np.mean([output[e]['macro_f1'] for e in ['push_up','squat']]))
    output['mean_auto_view_f1']=float(np.mean([output[e]['auto_view_macro_f1'] for e in ['push_up','squat']]))
    return output
def main():
    guard();rows,split=load();docs=ROOT/'Sigmate/docs/training';docs.mkdir(exist_ok=True)
    counts={}
    for r in rows:
        key=f"{r['split']}/{r['exercise']}/{r['view']}/{r['original_label']}"
        counts[key]=counts.get(key,0)+1
    save_json(docs/'mendeley-split.json',{'subjects':split,'stratification_audit':counts,
      'policy':'seeded participant allocation minimizing exercise/view/quality clip-count imbalance; all cells required in each split; no model outcomes used'})
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation'];test=[r for r in rows if r['split']=='test']
    train_e={e:[r for r in train if r['exercise']==e] for e in ['push_up','squat']}
    view_models={e:view_fit(g) for e,g in train_e.items()}
    weights={};noise=[]
    for e,g in train_e.items():weights[e],audit=oof_weights(g);noise+=audit
    save_json(docs/'mendeley-oof-label-audit.json',noise)
    pairs=projections();rounds=[];best=None;baseline=None;meaningful=False
    for config in ROUNDS:
        guard();tick=time.perf_counter();models={}
        for e,g in train_e.items():
            w=weights[e] if config['noise'] else np.ones(len(g))
            if config['kind']=='linear':
                x,y,v,a=arrays(g);quality=linear_fit(a,y,w)
            else:
                quality=cnn_fit(g,[r for r in val if r['exercise']==e],w,config,pairs[e])
            models[e]={'view_model':view_models[e],'quality_model':quality}
        metrics=report(val,models);score=metrics['mean_auto_view_f1']
        record={'round':config['round'],'change':config['change'],'validation':metrics,'seconds':time.perf_counter()-tick}
        rounds.append(record);save_json(docs/f'mendeley-round-{config["round"]}.json',record)
        print('ROUND',config['round'],config['change'],json.dumps({'auto_f1':score,'known_f1':metrics['mean_macro_f1']}),flush=True)
        if baseline is None:baseline=score
        elif score>=baseline+.005:meaningful=True
        if best is None or score>best['score']+.001:best={'score':score,'models':models,'config':config}
        if config['round']==3 and not meaningful:print('Early stop: no meaningful gain by round 3',flush=True);break
    guard()
    bundle={'schema_version':1,'dataset':'Mendeley kgbb3yn47p v3','license':'CC BY 4.0',
      'labels':['good','bad'],'views':VIEWS,'sequence_length':48,'features':35,'view_templates_default':False,
       'label_scope':'weak clip-quality labels inherited by segmented reps; not joint labels',
      'feature_contract':'dtw_features v1: normalized shared body joints 5..16 x/y*0.15, then 11 angle/ratio/offset features',
      'selected_round':best['config']['round'],'counter_min_range':12,'subjects':split,'exercises':best['models']}
    out=ROOT/'Sigmate/ai/sigmate-ai-demo/artifacts/quality';out.mkdir(parents=True,exist_ok=True)
    save_json(out/'quality-bundle.json',bundle)
    final=report(test,best['models'])
    bundle['experimental']=True
    bundle['heldout_summary']={e:final[e]['auto_view_macro_f1'] for e in ['push_up','squat']}
    bundle['warning_by_exercise']={e:
        ('참가자 홀드아웃 분류 성능이 낮아 참고용입니다.' if final[e]['auto_view_macro_f1']<.65
         else '실기기 정확도는 아직 측정하지 않은 실험적 추정입니다.') for e in ['push_up','squat']}
    save_json(out/'quality-bundle.json',bundle)
    save_json(docs/'mendeley-test-metrics.json',{'selected_round':best['config']['round'],'rounds':len(rounds),'test':final,
              'test_policy':'one evaluation after validation selection'})
    lines=['','## Mendeley good/bad extension','',
      'Participant holdout and automatic-view validation F1 select the round. Original MM-Fit rounds above are retained.','',
      '| Round | One change | Validation known-view macro F1 | Auto-view macro F1 |',
      '|---|---|---:|---:|']
    for r in rounds:lines.append(f'| {r["round"]} | {r["change"]} | {r["validation"]["mean_macro_f1"]:.4f} | {r["validation"]["mean_auto_view_f1"]:.4f} |')
    lines+=['',f'Selected round: {best["config"]["round"]}. Test mean auto-view F1: {final["mean_auto_view_f1"]:.4f}.',
            'OOF flags are suspicion, not corrected ground truth; original labels remain intact.',
            'MM-Fit 3D projections are unlabelled consistency pairs, never assigned good/bad truth.']
    with (docs/'rounds.md').open('a') as f:f.write('\n'.join(lines)+'\n')
    print('FINAL',json.dumps(final,default=lambda a:a.tolist()),flush=True)
if __name__=='__main__':main()
