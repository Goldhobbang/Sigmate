"""Actual selected Mendeley video -> detector -> coach/classifier -> saved session."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/workspace/training')
def main():
    repo=ROOT/'Sigmate';demo=repo/'ai/sigmate-ai-demo'
    bundle=json.loads((demo/'artifacts/quality/quality-bundle.json').read_text())
    subjects=set(bundle['subjects']['test'])
    audit=json.loads((ROOT/'data/mendeley/clip-audit.json').read_text())
    reports=[]
    for e,label in [('push_up',1),('squat',0)]:
        candidates=[r for r in audit if r['subject'] in subjects and r['exercise']==e and
                    r['label']==label and r['status']=='accepted']
        row=max(candidates,key=lambda r:r['reliable_fraction'])
        output=ROOT/'sessions'/f'quality-{time.strftime("%Y%m%d-%H%M%S")}-{e}'
        command=[sys.executable,str(demo/'webcam_demo.py'),'--exercise',e,
          '--source',str(ROOT/'data/mendeley/videos'/row['file']),
          '--quality-model',str(demo/'artifacts/quality/quality-bundle.json'),
          '--headless','--max-frames','600','--max-seconds','300',
          '--font',str(ROOT/'cache/fonts/NotoSansKR.ttf'),'--output-dir',str(output)]
        subprocess.run(command,check=True,timeout=600)
        summary=json.loads((output/'summary.json').read_text())
        estimates=[r['quality'] for r in summary['reps'] if r.get('quality',{}).get('available',False)]
        if summary['frames']==0 or not estimates:raise RuntimeError('no real-video quality path reached')
        if not (output/'overlay.mp4').is_file():raise RuntimeError('overlay missing')
        reports.append({'exercise':e,'source':row['file'],'original_clip_label':row['original_label'],
          'frames':summary['frames'],'completed_reps':summary['repetitions'],
          'quality_events':len(estimates),'views':sorted({q['view'] for q in estimates}),
          'bad_probabilities':[q['bad_probability'] for q in estimates],
          'processing_fps':summary['processing_fps'],'session':str(output),
          'interpretation':'E2E plumbing only; not a new held-out accuracy estimate'})
    (repo/'docs/training/mendeley-e2e.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(reports,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
