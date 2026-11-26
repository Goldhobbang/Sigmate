from pathlib import Path
import html,json,uuid
import ipywidgets as W
from IPython.display import display,Markdown,Image
from sigmate_rep_runtime import RepetitionQualityModel
from sigmate_pushup_side_runtime import SideQualityModel

class RepetitionApp:
    def __init__(self,model_dir=None,default_video=''):
        self.model=RepetitionQualityModel(model_dir);self.primary=SideQualityModel();self.result=None
        self.path=W.Text(value=default_video,description='영상 경로',layout=W.Layout(width='100%'))
        self.side=W.Checkbox(value=False,description='측면 푸시업 영상입니다',indent=False)
        self.upload=W.FileUpload(accept='.mp4,.mov,.avi,.webm,.mkv',multiple=False,description='영상 업로드')
        self.run=W.Button(description='반복 동작 분석',icon='play',button_style='primary');self.message=W.HTML();self.output=W.Output()
        self.upload.observe(self.uploaded,names='value');self.run.on_click(self.analyze)
        self.view=W.VBox([W.HTML('<h2>푸시업 반복 동작 분석</h2><p>측면에서 전신이 보이도록 두 번 이상 움직여 주세요. 반복 구간은 자동 추정하며 깊이·몸통 측정값을 보여줍니다.</p>'),self.upload,self.path,self.side,self.run,self.message,self.output])
    def uploaded(self,change):
        values=change['new'];items=list(values.values()) if isinstance(values,dict) else list(values)
        if not items:return
        item=items[0];suffix=Path(item['name']).suffix.lower()
        if suffix not in ('.mp4','.mov','.avi','.webm','.mkv'):self.message.value='지원하지 않는 영상 형식입니다.';return
        root=self.model.root/'uploads';root.mkdir(exist_ok=True);p=root/(uuid.uuid4().hex+suffix);p.write_bytes(bytes(item['content']));self.path.value=str(p);self.side.value=False
    def analyze(self,b=None):
        if not self.side.value:self.message.value='측면에서 촬영한 영상인지 확인해 주세요.';return
        self.run.disabled=True;self.message.value='관절을 추출하고 반복 구간을 분석하고 있습니다.'
        with self.output:
            self.output.clear_output(wait=True)
            try:
                p=Path(self.path.value.strip())
                if not p.is_file():raise ValueError('영상 경로를 확인해 주세요.')
                r=self.model.analyze_video(p,view='side')
                primary=self.primary.predict_npz(r['pose_archive'],view='side')
                self.result=dict(primary=primary,repetition_analysis=r)
                title={'correct':'올바른 자세','needs_correction':'교정 필요','unable_to_assess':'판정 보류'}[primary['status']]
                display(W.HTML('<h3>'+title+'</h3><p>'+html.escape(primary['feedback'])+'</p>'))
                if primary['score_good'] is not None:display(Markdown(f"기존 측면 모델 good 분류 점수: {primary['score_good']:.3f}. 점수는 정확도나 보정된 확률이 아닙니다."))
                display(Markdown('반복 기반 분류기는 검증 성능이 낮아 기본 판정에 사용하지 않습니다. 아래는 반복별 측정값입니다.'))
                rows=['|반복|구간(초)|최저 팔꿈치각|굽힘 범위|골반 처짐/몸통 길이|몸통 굽힘|','|---:|---|---:|---:|---:|---:|']
                def fmt(x,scale=1,suffix=''):return '측정 불가' if x is None else f'{x*scale:.1f}'+suffix
                for rep in r['repetitions']:
                    m=rep['measurements'];rows.append(f"|{rep['index']}|{rep['start_seconds']:.2f}–{rep['end_seconds']:.2f}|{fmt(m['elbow_bottom_deg'],suffix='°')}|{fmt(m['elbow_range_deg'],suffix='°')}|{fmt(m['hip_sag_bottom'],100,'%')}|{fmt(m['body_bend_bottom_deg'],suffix='°')}|")
                if r['repetitions']:display(Markdown('\n'.join(rows)))
                display(Markdown('위 값은 관절로 추정한 측정치입니다. 반복별·관절별 정답으로 검증한 교정 판정은 아닙니다. 반복 구간이 맞는지 아래 시작·최저 자세 미리보기로 확인하세요.'))
                if r.get('repetition_preview'):display(Image(filename=r['repetition_preview']))
                self.message.value='분석 완료'
            except Exception as error:self.message.value='분석 오류: '+html.escape(str(error))
        self.run.disabled=False
    def display(self):display(self.view)

def show_results(model_dir=None):
    root=Path(model_dir or Path(__file__).parent/'sigmate_pushup_rep_v2');r=json.loads((root/'results.json').read_text());new=r['test'];old=r['previous_side_test']
    display(Markdown(f"|같은 측면 테스트 8개|이전 영상 요약 모델|반복 단위 모델|\n|---|---:|---:|\n|정답 수|{round(old['accuracy']*8)}/8|{round(new['accuracy']*8)}/8|\n|정확도|{old['accuracy']:.1%}|{new['accuracy']:.1%}|"))
    display(Markdown(f"모델 선택을 포함한 참가자 분리 중첩 교차검증: {r['nested_cv']['accuracy']:.1%}. 새 반복 모델은 기존 모델을 대체하지 않습니다. 위 전체 정확도는 보류 기준 적용 전 이진 분류 결과이며, 화면의 기본 판정은 기존 측면 모델입니다. 테스트 참가자는 이전 실험에서 재사용했습니다. 반복별 교정 정확도는 아직 측정하지 않았습니다."))
