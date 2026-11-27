Sigmate 학습 완료 모델 묶음

압축을 같은 폴더에 풀고 Sigmate_Model_Ready.ipynb를 주피터에서 실행하세요. 모델은 sigmate_models_v2 폴더에 있습니다. 영상과 기존 전처리 자료는 포함하지 않았습니다. 새 영상을 업로드해 사용할 수 있습니다.

필수: Python 3.12, numpy, torch. 영상 입력에는 mediapipe와 opencv-python, 주피터 화면에는 ipywidgets가 필요합니다. FastAPI API를 사용할 때는 fastapi와 httpx가 필요합니다. 학습용 sklearn은 추론에 필요하지 않습니다.

Python 예시:
from sigmate_quality_runtime_v2 import QualityModel
model=QualityModel()
result=model.analyze_video('/path/to/video.mp4','squat')
print(result)

관절 API: from sigmate_model_api_v2 import create_app; app=create_app()
POST /api/v1/pose-quality에 15 FPS world/visibility/presence/selected_boxes/timestamps_ms/detected/track_id/exercise JSON을 전달합니다. 카메라 연결과 외부 서버 배포는 포함되지 않았습니다.

한계와 실패 사례, 전체 테스트 지표는 sigmate_models_v2/MODEL_CARD.md 및 results.json, verification.json을 확인하세요.
