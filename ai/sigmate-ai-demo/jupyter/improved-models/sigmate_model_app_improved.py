from pathlib import Path
import json,html,uuid
import ipywidgets as W
from IPython.display import display,Markdown
from sigmate_quality_runtime_improved import QualityModel
class ModelApp:
    def __init__(self,model_dir=None,default_video=''):
        self.model=QualityModel(model_dir);self.result=None
        self.exercise=W.Dropdown(options=[('푸시업','push_up'),('스쿼트','squat')],description='운동')
        self.path=W.Text(value=str(default_video),description='영상 경로',layout=W.Layout(width='100%'))
        self.upload=W.FileUpload(accept='.mp4,.mov,.avi,.webm,.mkv',multiple=False,description='영상 업로드')
        self.run=W.Button(description='자세 분석 실행',icon='play',button_style='primary');self.output=W.Output();self.message=W.HTML()
        self.upload.observe(self.on_upload,names='value');self.run.on_click(self.analyze)
        self.view=W.VBox([W.HTML('<h2>Sigmate 개선 모델</h2><p>운동을 선택하고 영상 경로를 입력하거나 영상을 업로드하세요.</p>'),self.exercise,self.upload,self.path,self.run,self.message,self.output])
    def on_upload(self,change):
        values=change['new'];items=list(values.values()) if isinstance(values,dict) else list(values)
        if not items:return
        item=items[0];suffix=Path(item['name']).suffix.lower()
        if suffix not in ('.mp4','.mov','.avi','.webm','.mkv'):self.message.value='지원하지 않는 영상 형식입니다.';return
        root=self.model.root/'uploads';root.mkdir(exist_ok=True);p=root/(uuid.uuid4().hex+suffix);p.write_bytes(bytes(item['content']));self.path.value=str(p)
    def analyze(self,b=None):
        self.run.disabled=True;self.message.value='관절을 추출하고 자세를 분석하고 있습니다.'
        with self.output:
            self.output.clear_output(wait=True)
            try:
                p=Path(self.path.value.strip())
                if not p.is_file():raise ValueError('존재하는 영상 경로를 입력하거나 영상을 업로드하세요.')
                r=self.model.analyze_video(p,self.exercise.value);self.result=r
                title={'correct':'올바른 자세','needs_correction':'교정 필요','unable_to_assess':'판정 보류'}[r['status']]
                score=r.get('score_good');extra=f'<p>good 분류 점수: {score:.3f}</p>' if score is not None else ''
                display(W.HTML(f'<div style="padding:20px;border:2px solid #4667bb;border-radius:10px"><h3>{title}</h3><p>{html.escape(r["feedback"])}</p>{extra}</div>'))
                display(Markdown('영상 전체의 good/bad 분류입니다. 분류 점수는 정확도나 보정된 확신도가 아닙니다. 특정 관절의 오류 원인은 학습하지 않았습니다.'))
                details=W.Output()
                with details:print(json.dumps(r,ensure_ascii=False,indent=2))
                acc=W.Accordion(children=[details],selected_index=None);acc.set_title(0,'분석 결과 상세');display(acc);self.message.value='분석 완료'
            except Exception as e:self.message.value='분석 오류: '+html.escape(str(e))
        self.run.disabled=False
    def display(self):display(self.view)
def show_metrics(model_dir=None):
    root=Path(model_dir or Path(__file__).parent/'sigmate_models_improved_v1');results=json.loads((root/'results.json').read_text())
    lines=['|운동|동일 테스트 영상|기존 정확도|개선 정확도|Macro F1|','|---|---:|---:|---:|---:|']
    for ex,name in [('push_up','푸시업'),('squat','스쿼트')]:
        r=results[ex];m=r['test_common'];lines.append(f"|{name}|{m['count']}|{r['previous_accuracy']:.1%}|{m['accuracy']:.1%}|{m['macro_f1']:.3f}|")
    display(Markdown('\n'.join(lines)));display(Markdown('기존 테스트 참가자를 재사용한 비교입니다. 새 사용자 성능을 검증한 결과는 아닙니다. 판정 보류로 제외하기 전 전체 영상의 정확도입니다.'))
