from pathlib import Path
import html,json,uuid
import ipywidgets as W
from IPython.display import display,Markdown
from sigmate_quality_runtime_v2 import QualityModel

class ModelApp:
    def __init__(self,model_dir=None,default_video=''):
        self.model=QualityModel(model_dir);self.result=None
        self.exercise=W.Dropdown(options=[('스쿼트','squat'),('푸시업','push_up')],description='운동')
        self.path=W.Text(value=str(default_video),description='영상 경로',layout=W.Layout(width='100%'))
        self.upload=W.FileUpload(accept='.mp4,.mov,.avi,.webm,.mkv',multiple=False,description='영상 업로드')
        self.run=W.Button(description='자세 분석 실행',button_style='primary',icon='play');self.output=W.Output();self.message=W.HTML()
        self.upload.observe(self.on_upload,names='value');self.run.on_click(self.analyze)
        self.view=W.VBox([W.HTML('<h2>Sigmate 자세 분석</h2><p>운동을 선택하고 영상 파일을 업로드하거나 서버의 영상 경로를 입력하세요.</p>'),self.exercise,self.upload,self.path,self.run,self.message,self.output])
    def on_upload(self,change):
        values=change['new'];items=list(values.values()) if isinstance(values,dict) else list(values)
        if not items:return
        item=items[0];name=item['name'];suffix=Path(name).suffix.lower()
        if suffix not in ('.mp4','.mov','.avi','.webm','.mkv'):self.message.value='지원하지 않는 영상 형식입니다.';return
        root=self.model.root/'uploads';root.mkdir(exist_ok=True);path=root/(uuid.uuid4().hex+suffix);path.write_bytes(bytes(item['content']));self.path.value=str(path);self.message.value='업로드 완료. 자세 분석 실행을 누르세요.'
    def analyze(self,b=None):
        self.run.disabled=True;self.message.value='관절을 추출하고 자세를 분석하고 있습니다.'
        with self.output:
            self.output.clear_output(wait=True)
            try:
                path=Path(self.path.value.strip())
                if not path.is_file():raise ValueError('존재하는 영상 경로를 입력하거나 영상을 업로드하세요.')
                result=self.model.analyze_video(path,self.exercise.value);self.result=result
                color={'correct':'#16803d','needs_correction':'#b45309','unable_to_assess':'#475569'}[result['status']]
                title={'correct':'모델 판정: 올바른 자세','needs_correction':'모델 판정: 교정 필요','unable_to_assess':'모델 판정: 판정 불가'}[result['status']]
                probability=result.get('probability_good');extra=f'<p>good 모델 확률: {probability:.1%}</p>' if probability is not None else ''
                display(W.HTML(f'<div style="padding:20px;border:2px solid {color};border-radius:10px"><h3 style="color:{color}">{title}</h3><p>{html.escape(result["feedback"])}</p>{extra}</div>'))
                display(W.HTML('<p>영상 전체의 good/bad 분류 결과입니다. 특정 관절의 오류 원인은 출력하지 않습니다. 모델 확률은 실제 정확도나 보정된 확신도가 아닙니다.</p>'))
                details=W.Output()
                with details:print(json.dumps(result,ensure_ascii=False,indent=2))
                accordion=W.Accordion(children=[details],selected_index=None);accordion.set_title(0,'분석 결과 상세');display(accordion)
                self.message.value='분석 완료'
            except Exception as e:self.message.value='분석 실패: '+html.escape(str(e))
        self.run.disabled=False
    def display(self):display(self.view)

def show_metrics(model_dir=None):
    model=QualityModel(model_dir);results=json.loads((model.root/'results.json').read_text())
    lines=['| 운동 | 테스트 영상 | 정확도 | Macro F1 |','|---|---:|---:|---:|']
    for ex,name in [('push_up','푸시업'),('squat','스쿼트')]:
        m=results[ex]['test'];lines.append(f"| {name} | {m['count']} | {m['accuracy']:.1%} | {m['macro_f1']:.3f} |")
    display(Markdown('\n'.join(lines)))
    display(Markdown('기존 테스트 참가자 집단을 재사용한 결과입니다. 실제 서비스의 새 사용자 성능과 구간별·관절별 교정 성능을 보장하지 않습니다.'))
