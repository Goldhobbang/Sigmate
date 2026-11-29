"""Training-only good templates and residual ranking, with no joint-error labels."""
from pathlib import Path
import json,copy
import numpy as np
from .data import ROOT,guard
from .inference import VIEWS
from sigmate_ai.coach.reference import build_reference,save_json,signed_errors,RULES,finite_mean
from sigmate_ai.coach.geometry import primary,features,resample,normalize
def main():
    guard()
    docs=ROOT/'Sigmate/docs/training';base=ROOT/'data/mendeley'
    split=json.loads((docs/'mendeley-split.json').read_text())['subjects']
    rows=json.loads((base/'repetitions.json').read_text())
    rows=[r for r in rows if r['subject'] in split['train']]
    noise=json.loads((docs/'mendeley-oof-label-audit.json').read_text())
    weight={(r['clip'],r['rep_index']):r['sample_weight'] for r in noise}
    for r in rows:
        with np.load(base/'reps'/r['file']) as f:r['pose']=f['pose']
    from sigmate_ai.coach.train import load_sets
    from sigmate_ai.coach.geometry import rep_windows
    mm,_=load_sets(ROOT/'data/mmfit')
    anchors={e:[] for e in ['push_up','squat']}
    for s in mm:
        if s['split']!='train':continue
        windows,_=rep_windows(s['pose3'],s['exercise'])
        if not windows:continue
        a,b=windows[0];p=resample(s['pose3'][a:b])
        if np.isfinite(p[:,5:]).mean()>.9:anchors[s['exercise']].append(p)
    out=ROOT/'Sigmate/ai/sigmate-ai-demo/artifacts/quality';out.mkdir(exist_ok=True)
    residual_audit={}
    for e in ['push_up','squat']:
      for view in VIEWS:
        group=[r for r in rows if r['exercise']==e and r['view']==view]
        good=[r['pose'] for r in group if r['label']==0 and weight.get((r['clip'],r['rep_index']),1)>=1]
        excluded_good=sum(r['label']==0 and weight.get((r['clip'],r['rep_index']),1)<1 for r in group)
        angle={'front':0.,'side':np.pi/2,'diagonal':np.pi/4}[view]
        projected=[]
        for p in anchors[e][:5]:
            width=finite_mean(p[:,5,[0,2]]-p[:,6,[0,2]],axis=0)
            width=width/max(np.linalg.norm(width),1e-6)
            forward=np.array([-width[1],width[0]])
            direction=np.cos(angle)*width+np.sin(angle)*forward
            horizontal=np.einsum('tjc,c->tj',p[:,:,[0,2]],direction)
            projected.append(np.stack([horizontal,-p[:,:,1]],-1))
        if len(good)<5:raise ValueError('too few train-good references for '+e+'/'+view)
        ref=build_reference(good+projected,e,k=3)
        signals=[primary(features(p),e) for p in good]
        low=[np.nanpercentile(a,10) for a in signals];rom=[np.nanpercentile(a,90)-np.nanpercentile(a,10) for a in signals]
        ref['depth_calibration']={'bottom_limit':float(np.percentile(low,95)+3),
          'bottom_median':float(np.median(low)),'rom_limit':float(np.percentile(rom,10)*.85),
          'source':'Mendeley train-good only'}
        ref.update(view=view,quality_labels='Mendeley original clip-good labels, weak repetition labels',
          training_subjects=split['train'],test_subjects=split['test'],mendeley_good_reps=len(good),
          mmfit_unlabelled_3d_anchors=len(projected),
          source_license='Mendeley kgbb3yn47p v3, CC BY 4.0')
        stats={}
        by_label={}
        # Bounded residual aggregation from training data only.
        for label in [0,1]:
            chosen=[r for r in group if r['label']==label]
            indices=np.unique(np.linspace(0,len(chosen)-1,min(60,len(chosen)),dtype=int))
            residuals=[]
            for i in indices:
                _,delta,joints=signed_errors(chosen[i]['pose'],ref)
                residuals.append(finite_mean(np.abs(delta)/np.asarray(ref['feature_std']),axis=0))
            by_label[label]=finite_mean(residuals,axis=0)
        priority={}
        for name,idx,sign,joints,cue in RULES[e]:
            numerator=float(finite_mean(by_label[1][idx]))
            denominator=float(finite_mean(by_label[0][idx]))
            priority[name]=float(np.clip(numerator/max(denominator,.1),.5,4)) if np.isfinite(numerator+denominator) else 1.
        ref['cue_priority']=priority
        save_json(out/f'reference-{e}-{view}.json',ref)
        residual_audit[e+'/'+view]={'train_good_reps':len(good),'oof_suspect_good_not_in_template':excluded_good,'mmfit_3d_anchors':len(projected),
            'feature_names':ref['feature_names'],'good_abs_standardized_residual':by_label[0],
            'bad_abs_standardized_residual':by_label[1],'cue_priority':priority,
            'interpretation':'difference/ranking only; original good/bad labels do not identify faulty joints or error type'}
    save_json(docs/'mendeley-residual-audit.json',residual_audit)
    print('Exported six training-only view templates',flush=True)
if __name__=='__main__':main()
