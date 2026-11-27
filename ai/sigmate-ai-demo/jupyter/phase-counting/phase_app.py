"""Jupyter upload UI for squat sit/stand and pushup down/up counting."""
from pathlib import Path
import html,json,uuid
import ipywidgets as W
from IPython.display import display,Markdown,Video
from phase_video import analyze_video


class PhaseCountingApp:
    def __init__(self,model_dir=None):
        self.model_dir=model_dir;self.result=None
        self.exercise=W.Dropdown(options=[('스쿼트: sit / stand','squat'),('푸시업: down / up','push_up')],description='운동')
        self.path=W.Text(description='영상 경로',layout=W.Layout(width='100%'))
        self.upload=W.FileUpload(accept='.mp4,.mov,.avi,.mkv,.webm',multiple=False,description='영상 업로드')
        self.side=W.Checkbox(value=False,description='측면에서 한 사람의 전신이 보이는 영상입니다',indent=False)
        self.run=W.Button(description='상태와 횟수 분석',icon='play',button_style='primary')
        self.message=W.HTML();self.output=W.Output()
        self.upload.observe(self.uploaded,names='value');self.run.on_click(self.analyze)
        self.view=W.VBox([W.HTML('<h2>운동 상태·횟수 측정</h2><p>스쿼트 stand → sit → stand, 푸시업 up → down → up이 완성되면 1회입니다. 영상마다 새로 셉니다.</p>'),self.exercise,self.upload,self.path,self.side,self.run,self.message,self.output])

    def uploaded(self,change):
        values=change['new'];items=list(values.values()) if isinstance(values,dict) else list(values)
        if not items:return
        item=items[0];suffix=Path(item['name']).suffix.lower()
        if suffix not in ('.mp4','.mov','.avi','.mkv','.webm'):self.message.value='지원하는 영상 형식을 선택해 주세요.';return
        root=Path(__file__).parent/'uploads';root.mkdir(exist_ok=True);p=root/(uuid.uuid4().hex+suffix)
        p.write_bytes(bytes(item['content']));self.path.value=str(p);self.side.value=False

    def analyze(self,_=None):
        if not self.side.value:self.message.value='측면 촬영과 전신이 보이는지 확인해 주세요.';return
        p=Path(self.path.value.strip())
        if not p.is_file():self.message.value='영상을 업로드하거나 올바른 서버 경로를 입력하세요.';return
        self.run.disabled=True;self.message.value='관절을 추출하고 상태 전환을 세고 있습니다.'
        with self.output:
            self.output.clear_output(wait=True)
            try:
                self.result=analyze_video(p,self.exercise.value,model_dir=self.model_dir)
                self.render(self.result)
                self.message.value='분석 완료'
            except Exception as e:self.message.value='분석 오류: '+html.escape(str(e))
        self.run.disabled=False

    def render(self,r):
        display(Markdown(f"### 관측한 완료 동작: **{r['count']}회**\n\n상태: `{r['last_state']}` · 관절 관측 비율: {r['observed_fraction']:.1%}"))
        if r.get('tracking_status')=='unavailable':display(Markdown('관절을 안정적으로 얻지 못해 횟수를 측정하지 못했습니다. 0회 운동했다는 뜻이 아닙니다.'))
        elif r.get('tracking_status')=='partial':display(Markdown('관절 누락이 많아 일부 동작이 횟수에서 빠졌을 수 있습니다. 결과 영상에서 확인해 주세요.'))
        rows=['|회차|시작(초)|sit / down 확인(초)|복귀 확인(초)|','|---:|---:|---:|---:|']
        for e in r['events']:rows.append(f"|{e['count']}|{e['start_seconds']:.2f}|{e['bottom_seconds']:.2f}|{e['end_seconds']:.2f}|")
        if r['events']:display(Markdown('\n'.join(rows)))
        if r.get('annotated_video'):display(Video(filename=r['annotated_video'],embed=True,width=640))
        display(Markdown('자세의 good/bad를 판정하는 모델과 별개입니다. 상태 라벨 없이 학습한 초기 모델이며, 이 영상의 횟수를 정답으로 검증했다는 뜻은 아닙니다. 검출 누락이나 얕은 움직임은 세지 못할 수 있습니다.'))
        display(Markdown('결과 JSON: `'+str(r.get('result_file',''))+'`'))

    def display(self):display(self.view)


def show_model_status(model_dir=None):
    root=Path(model_dir or Path(__file__).parent/'models')
    rows=['|운동|출력 상태|학습 참가자|학습 영상|학습 관절각 평균(도)|','|---|---|---:|---:|---|']
    for exercise in ('squat','push_up'):
        c=json.loads((root/(exercise+'.json')).read_text())
        rows.append(f"|{exercise}|{' / '.join(c['labels'])}|{len(c['training_subjects'])}|{c['training_videos']}|{c['means_degrees'][0]:.1f}, {c['means_degrees'][1]:.1f}|")
    display(Markdown('\n'.join(rows)))
    display(Markdown('학습 방식: 관절각의 두 분포를 찾는 비지도 모델. 프레임별 상태 정답은 사용하지 않았고, 상태·횟수 정확도를 임의로 표시하지 않습니다.'))
