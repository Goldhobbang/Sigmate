"""Final static artifact checks, MM-Fit regressions, and parity fixtures."""
import json,time
from pathlib import Path
import numpy as np
from .data import ROOT,guard
from .inference import QualityPredictor,VIEWS
from sigmate_ai.coach.reference import load_reference,save_json,summarize,synthetic_bad,RULES
from sigmate_ai.coach.train import load_sets,get_reps,count_set

def cue_metrics(pools,choose):
    counts={r[0]:dict(tp=0,fp=0,fn=0) for e in RULES for r in RULES[e]}
    normal_fp=normal_n=0
    for e,pool in pools.items():
        indices=np.unique(np.linspace(0,len(pool)-1,min(50,len(pool)),dtype=int))
        names=[r[0] for r in RULES[e]]
        for i in indices:
          for kind in [None]+names:
            pose=pool[i] if kind is None else synthetic_bad(pool[i],e,kind)
            ref=choose(pose,e);pred={v['type'] for v in summarize(pose,ref)['errors']}
            if kind is None:normal_n+=1;normal_fp+=bool(pred)
            for name in names:
                counts[name]['tp']+=int(name==kind and name in pred)
                counts[name]['fp']+=int(name!=kind and name in pred)
                counts[name]['fn']+=int(name==kind and name not in pred)
    for c in counts.values():c['f1']=2*c['tp']/max(2*c['tp']+c['fp']+c['fn'],1)
    return {'macro_f1':float(np.mean([v['f1'] for v in counts.values()])),
            'by_type':counts,'candidate_normal_false_positive_rate':normal_fp/max(normal_n,1)}

def main():
    guard();base=ROOT/'Sigmate';artifact=base/'ai/sigmate-ai-demo/artifacts/quality'
    predictor=QualityPredictor(artifact/'quality-bundle.json')
    reference={e:load_reference(base/'ai/sigmate-ai-demo/artifacts/mmfit'/f'{e}.json') for e in ['push_up','squat']}
    views={e:{v:load_reference(artifact/f'reference-{e}-{v}.json') for v in VIEWS} for e in reference}
    def choose(pose,e):
        prediction=predictor.predict(pose,e)
        return views[e][prediction['view']] if prediction['view_confidence']>=.6 else reference[e]
    sets,_=load_sets(ROOT/'data/mmfit');pools,_=get_reps(sets,'test')
    counts=[]
    for s in sets:
        if s['split']=='test':
            predicted=count_set(s['pose'],s['exercise'],{'adaptive':True,'min_range':predictor.bundle.get('counter_min_range',18)})
            counts.append(dict(exercise=s['exercise'],expected=s['expected'],predicted=predicted))
    current=cue_metrics(pools,lambda pose,e:reference[e])
    extended=cue_metrics(pools,choose)
    report={'counting_source':'MM-Fit labels.csv; Mendeley has no annotated rep counts',
      'counting_mae':float(np.mean([abs(v['predicted']-v['expected']) for v in counts])),
      'exact_set_accuracy':float(np.mean([v['predicted']==v['expected'] for v in counts])),
      'historical_requested_synthetic_macro_f1':.638,
      'parent_00e8f29_synthetic_macro_f1':.7697112663513039,
      'preserved_mmfit_mode':current,'auto_view_templates':extended}
    save_json(base/'docs/training/mendeley-regression.json',report)
    rows=json.loads((ROOT/'data/mendeley/repetitions.json').read_text())
    test=set(predictor.bundle['subjects']['test']);cases=[]
    for e in reference:
      for view in VIEWS:
       for label in [0,1]:
        group=[r for r in rows if r['subject'] in test and r['exercise']==e and r['view']==view and r['label']==label]
        if not group:continue
        r=group[len(group)//2]
        with np.load(ROOT/'data/mendeley/reps'/r['file']) as f:p=f['pose']
        cases.append(dict(exercise=e,view=view,original_label=r['original_label'],
                          pose=p,expected=predictor.predict(p,e)))
    fixture=base/'apps/mobile/test/fixtures/quality-parity.json';save_json(fixture,cases)
    times=[]
    for _ in range(20):
        for c in cases:
            tick=time.perf_counter();predictor.predict(c['pose'],c['exercise'])
            times.append((time.perf_counter()-tick)*1000)
    save_json(base/'docs/training/mendeley-python-latency.json',{
       'platform':'RunPod CPU NumPy; not a physical phone benchmark',
       'includes':'resampling, pose features, view detection, quality inference',
       'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),'samples':len(times)})
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
