# INFU RETRO 해커톤 기획서와 데모

쓰던 링거폴대에 끼우는 AI 수액 모니터링 모듈 INFU RETRO를 전북 데이터 기반 AI·AX 해커톤에 내기 위한 저장소입니다.
웹 기획서, 병동 현황판 데모, 시뮬레이션 학습 데이터셋의 생성 코드와 샘플이 들어 있습니다.

**이 저장소의 학습 데이터와 모델 성능 수치는 물리 모델로 만든 가상(시뮬레이션) 데이터에서 나온 값입니다. 실제 환자 측정값이나 임상 성능이 아닙니다.**

## 바로 보기

| 무엇 | 파일 |
|---|---|
| 웹 기획서 | `index.html` |
| 병동 현황판 데모 | `demo/index.html` |
| 데이터셋 설명서 | `dataset/README.md` |

빌드 과정이 없는 정적 사이트입니다. 내려받아 `index.html`을 열면 됩니다. 기획서 안의 데모 영역은 브라우저에 따라 파일을 직접 열었을 때 보이지 않을 수 있으니, 그럴 때는 아래처럼 서버를 띄웁니다.

```bash
python -m http.server 5520
```

그다음 브라우저에서 `http://localhost:5520`을 엽니다.

## 구성

```
index.html                     웹 기획서 (문제, 데이터, 서비스, 모델 성능, 시연, 한계)
assets/demo-board.jpg          기획서 첫 화면의 데모 사진
demo/
  index.html                   병동 현황판 데모 (현황판, 모델 성능, 전북 현황, 데이터 안내)
  demo_data.js                 데모용 모델(랜덤포레스트)과 재생 세션
  sample_upload_human.csv      세션 파일 불러오기 체험용 (사람 병원)
  sample_upload_vet.csv        세션 파일 불러오기 체험용 (동물병원)
  train_demo_model.py          데모용 모델 학습과 내보내기
dataset/
  README.md                    데이터셋 설명서 (컬럼, 라벨 규칙, 검증 결과, 한계)
  generate_iv_dataset.py       시뮬레이션 데이터 생성기
  split_by_state.sh            상태별 분리 (10초, 30초 파일)
  split_raw_by_state.py        상태별 분리 (10 Hz 파일)
  samples/                     사람 병원 3세션, 동물병원 3세션 샘플
```

## 데이터

| 구분 | 데이터 | 이 저장소에 있는 것 |
|---|---|---|
| 가상 | 시뮬레이션 학습 데이터셋. 사람 병원 20,000세션(기록 89,422시간), 동물병원 250세션 | 생성 코드와 샘플. 전체는 압축해서 2.1 GB라 저장소에 넣지 않았습니다 |
| 실측 | 원광대학교 간호학과 협력 모의 임상 데이터 | 없음 |
| 공공 | 전북 시군별 활동 간호사 수와 인구 | 없음. 내려받은 파일을 데모의 전북 현황 탭에서 불러옵니다 |

전체 데이터셋은 같은 인자로 생성기를 실행하면 똑같이 다시 만들어집니다. 저장소 맨 위 폴더에서 실행합니다.

```bash
python dataset/generate_iv_dataset.py human 20000 human/csv
python dataset/generate_iv_dataset.py vet 250 vet
```

상태별로 나누려면 이어서 실행합니다.

```bash
sh dataset/split_by_state.sh human "human/csv/human_2_full_30s_part*.csv" "human/csv/human_1_basic_10s_part*.csv" by_state/human
python dataset/split_raw_by_state.py "human/csv/human_1_basic_10s_part*.csv" "human/csv/human_3_raw_10hz_part*.csv" by_state/human/raw_10hz
```

데모용 모델을 다시 학습하려면 위 생성이 끝난 뒤 실행합니다. `demo/demo_data.js`가 새로 만들어집니다.

```bash
python demo/train_demo_model.py
```

필요한 패키지는 numpy, pandas, scikit-learn입니다. 사람 병원 20,000세션 생성에는 4코어로 약 15분이 걸립니다.

## 전북 현황 탭에 넣을 파일

첫 줄에 아래 세 항목이 있는 CSV 파일입니다.

```
시군,인구,활동간호사수
```

활동 간호사 수는 건강보험심사평가원 보건의료빅데이터개방시스템에서, 인구는 국가통계포털(KOSIS) 주민등록인구현황에서 내려받습니다. 파일을 불러올 때 기준 시점과 출처를 함께 적습니다.

## 웹에 올리기

정적 사이트라서 Vercel이나 GitHub Pages에 그대로 올릴 수 있습니다. 설정할 빌드 명령은 없고, 공개할 폴더는 저장소 맨 위입니다.

## 표기 원칙

- 가상 데이터와 실측 데이터를 섞어 적지 않습니다.
- 모델 성능은 가상 데이터 기준이라고 함께 적습니다.
- INFU RETRO는 감시하고 알리는 기기입니다. 유량을 제어하지 않으며 의료진의 확인을 대신하지 않습니다.
