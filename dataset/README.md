# 수액 무게-흔들림 시뮬레이션 학습 데이터셋 (상태별 분리)

수액백 무게가 줄어드는 과정과, 수액걸이의 흔들림이 그 무게 신호에 만드는 오차를 함께 담은 AI 학습용 데이터셋이다.
**전부 물리 모델로 만든 가상(시뮬레이션) 데이터이며 실제 환자·병원 측정값은 들어 있지 않다.**
원광대학교 간호학과와 협력한 모의 임상 데이터 같은 실측 데이터는 이 묶음에 포함돼 있지 않다.

- 생성일: 2026-12-30
- 사람 병원: 20,000세션, 기록 89,422시간
- 동물병원: 250세션, 기록 1,998시간
- 상태 라벨 9종으로 나눈 CSV 54개와 세션 정보 2개
- 분할: 세션 단위로 train 70% / val 10% / test 20%. 모든 파일에 `split`(10초 파일은 `분할`) 컬럼이 있다

## 묶음과 폴더 구성

파일 전송 한도 때문에 사람 병원 데이터를 2,400세션씩 9개 묶음으로 나눴다. 묶음마다 구조가 같고, 1번 묶음에 동물병원 250세션 전체가 들어 있다. 1번만으로도 쓸 수 있고, 아홉 개를 같은 폴더에 풀면 20,000세션이 된다.

| 묶음 | 사람 병원 세션 | 동물병원 |
|---|---|---|
| `iv_dataset_by_state_vol1of9.zip` | H00001~H02400 | V00001~V00250 (전체) |
| `iv_dataset_by_state_vol2of9.zip` | H02401~H04800 | |
| `iv_dataset_by_state_vol3of9.zip` | H04801~H07200 | |
| `iv_dataset_by_state_vol4of9.zip` | H07201~H09600 | |
| `iv_dataset_by_state_vol5of9.zip` | H09601~H12000 | |
| `iv_dataset_by_state_vol6of9.zip` | H12001~H14400 | |
| `iv_dataset_by_state_vol7of9.zip` | H14401~H16800 | |
| `iv_dataset_by_state_vol8of9.zip` | H16801~H19200 | |
| `iv_dataset_by_state_vol9of9.zip` | H19201~H20000 | |

```
iv_dataset_by_state_vol1of9.zip
├─ README.md
├─ human/                       사람 병원 2,400세션 (묶음마다, 9번은 800세션)
│  ├─ basic_10s/                10초 간격 기본 형식 (8개 컬럼)
│  │   0_normal_vol1.csv … 8_complete_vol1.csv
│  ├─ full_30s/                 30초 요약 (77개 컬럼)
│  ├─ raw_10hz/                 10 Hz 원파형 60초 클립 (17개 컬럼, 세션당 2개)
│  └─ human_4_sessions.csv      20,000세션 전체의 조건과 숨은 변수
├─ vet/                         동물병원 250세션 (1번 묶음에만, full_30s 는 79개 컬럼)
├─ generate_iv_dataset.py       생성기
├─ split_by_state.sh, split_raw_by_state.py   상태별 분리 스크립트
```

파일 이름 앞의 숫자가 라벨 코드이고, 뒤의 `vol1`~`vol9`가 묶음 번호다. 아래 행 수는 아홉 묶음을 합친 값이다. 한 세션의 행은 상태에 따라 여러 파일에 흩어지므로, 시간 순서가 필요하면 `session_id`(세션ID)와 `t_sec`(타임스탬프)로 다시 묶는다.

## 상태 라벨과 행 수

| 코드 | 파일 | 뜻 | 사람 30초 | 사람 10초 | 사람 10 Hz | 동물 30초 |
|---|---|---|---:|---:|---:|---:|
| 0 | normal | 정상 | 7,590,767 | 23,160,404 | 11,018,226 | 155,853 |
| 1 | sway | 흔들림 | 913,762 | 2,482,914 | 7,826,904 | 20,787 |
| 2 | slow_flow | 저속 | 764,882 | 2,282,605 | 1,601,498 | 26,261 |
| 3 | occlusion | 막힘 | 193,778 | 596,053 | 604,805 | 8,773 |
| 4 | fast_flow | 과속 | 114,314 | 342,707 | 400,008 | 2,255 |
| 5 | low_volume | 잔량부족 | 822,397 | 2,506,276 | 1,224,968 | 16,914 |
| 6 | line_pull | 라인당김 | 105,237 | 185,488 | 295,923 | 5,919 |
| 7 | sensor_error | 센서오류 | 30,802 | 70,690 | 48,657 | 675 |
| 8 | complete | 투여완료 | 194,706 | 564,798 | 979,011 | 2,360 |
| | 합계 | | 10,730,645 | 32,191,935 | 24,000,000 | 239,797 |

동물병원 10초 파일은 719,391행, 10 Hz 파일은 300,000행이다.

라벨 규칙 (위에 있을수록 우선):

1. `sensor_error` 로드셀 값 누락
2. `complete` 목표량을 다 넣은 뒤 수액백을 떼기 전
3. `occlusion` 실제 유속이 처방의 10% 미만
4. `slow_flow` 60% 미만
5. `fast_flow` 140% 초과
6. `line_pull` 라인이나 백을 당기는 힘 10 g 초과
7. `sway` 창 안의 최대 흔들림 5° 이상
8. `low_volume` 목표까지 남은 양이 10% 미만
9. `normal`

10 Hz 파일은 각 샘플에 그 시각의 10초 구간 라벨을 붙여 나눴다.

## basic_10s — 기본 형식

| 컬럼 | 설명 |
|---|---|
| 세션ID | 수액 1개 투여 기록 (H = 사람, V = 동물) |
| 타임스탬프(t) | 시작 후 경과 시간(초) |
| 측정 무게(g) | 그 순간의 로드셀 값. 흔들림, 잡음, 당김, ADC 튐이 그대로 섞여 있다 |
| 무게 변화량(Δw) | 직전 10초 대비 변화(g) |
| 누적 감소량(g) | 첫 측정값 − 현재 측정값 |
| 상태 라벨(Label) | 정상 / 흔들림 / 저속 / 막힘 / 과속 / 잔량부족 / 라인당김 / 센서오류 / 투여완료 |
| 라벨코드 | 0~8 |
| 분할 | train / val / test |

## full_30s — 학습용 요약

`y_` 로 시작하는 컬럼은 시뮬레이터만 아는 정답이다. 입력 특징으로 쓰면 안 된다.

| 묶음 | 컬럼 | 설명 |
|---|---|---|
| 식별 | `session_id`, `split`, `t_sec`, `hour_of_day` | 세션, 분할, 창이 끝나는 시각(초), 하루 중 시각 |
| 기본 | `weight_g`, `delta_w_g`, `cum_loss_g`, `label` | 창 마지막 순간의 측정 무게, 직전 창 대비 변화, 누적 감소량, 상태 |
| 무게 통계 | `weight_mean_g`, `weight_median_g`, `weight_std_g`, `weight_p2p_g`, `weight_ema_g` | 300개 샘플의 평균, 중앙값, 표준편차, 최대−최소, 중앙값의 지수이동평균 |
| 무게 기울기 | `weight_slope_1min_g_per_min`, `_5min_`, `_15min_` | 최근 1, 5, 15분의 무게 기울기 |
| 흔들림 센서 | `acc_x_rms_g`, `acc_y_rms_g`, `acc_z_rms_g`, `acc_z_p2p_g`, `gyro_rms_dps`, `gyro_max_dps`, `sway_freq_hz` | 가속도 진동 성분, 수직 충격, 자이로 각속도, 흔들림 주파수 |
| 무게-흔들림 결합 | `weight_2f_amp_g`, `weight_gyro2_corr` | 흔들림 주파수 2배에서의 무게 진동 진폭, 무게와 각속도 제곱의 상관계수 |
| 움직임 이력 | `motion_sec_5min`, `sec_since_motion` | 최근 5분 중 움직인 시간, 마지막 움직임 뒤 지난 시간 |
| 방울 | `drop_count_30s`, `drop_count_cum`, `gtt_per_min`, `gtt_per_min_5min`, `drop_interval_mean_s`, `drop_interval_cv` | 점적 센서의 방울 수, 누적, 분당 방울 수, 5분 평균, 방울 간격 평균과 변동계수 |
| 유속 추정 | `flow_weight_ml_per_h`, `flow_drop_ml_per_h`, `flow_mismatch_pct` | 무게 기준 유속, 방울 기준 유속, 둘의 차이(처방 대비 %) |
| 수액 | `fluid_type`, `container_type`, `bag_volume_ml`, `target_volume_ml`, `density_g_per_ml`, `viscosity_mpas`, `fluid_temp_c`, `ambient_temp_c` | 종류, 용기, 표시 용량, 목표 투여량, 밀도, 현재 온도에서의 점도, 수액 온도, 실온 |
| 세트와 처방 | `drop_factor_gtt_per_ml`, `set_type`, `catheter_gauge`, `prescribed_gtt_per_min`, `prescribed_ml_per_h`, `head_height_cm` | 방울수, 조절 방식, 카테터 굵기, 처방 속도, 수액 높이 |
| 환경 | `care_setting`, `pole_type`, `patient_group` (동물: `species`, `body_weight_kg`, `plan_type`) | 장소, 걸이 종류, 환자군 (동물: 종, 체중, 수액 계획) |
| 추정값 | `est_volume_ml`, `est_delivered_ml`, `est_remaining_ml` | 무게로 추정한 백 잔량, 투여량, 목표까지 남은 양 |
| 남은 시간 | `remain_time_gtt_min`, `remain_time_weight_min`, `remain_time_plan_min` | **gtt 기반** = 남은 양 × 방울수 ÷ 5분 평균 gtt. 무게 기울기 기반. 처방 속도 기반 |
| 정답: 양 | `y_true_weight_g`, `y_true_volume_ml`, `y_remaining_to_target_ml`, `y_remaining_pct` | 흔들림 없는 실제 무게, **실제 잔량**, 목표까지 실제 남은 양, 그 비율 |
| 정답: 유속과 시간 | `y_true_flow_ml_per_h`, `y_flow_ratio`, `y_remaining_time_actual_min`, `y_time_to_low_volume_min` | 실제 유속, 처방 대비 비율, 실제로 끝날 때까지 남은 시간, 잔량부족까지 남은 시간 |
| 정답: 흔들림 | `y_sway_amp_mean_deg`, `y_sway_amp_max_deg`, `y_sway_level`, `y_motion` | 흔들림 각도 진폭, 수준(0: 1° 미만, 1: 1~5°, 2: 5~15°, 3: 15° 이상), 움직임 종류 |
| 정답: 사건과 오차 | `y_event`, `y_line_pull_max_g`, `y_spike_count`, `y_weight_error_g`, `y_mean_weight_error_g`, `y_volume_error_ml` | 유량 사건 종류, 당김 힘, ADC 튐 횟수, 순간 무게 오차, 30초 평균 오차, 잔량 추정 오차 |

`y_event` 값: none, occlusion(막힘), kink(꺾임), free_flow(조절기 풀림), infiltration(침윤), positional(자세성 막힘), additive(약물 혼합), complete.

## raw_10hz — 원파형

`clip_id`, `session_id`, `split`, `t_sec`, `label`, `weight_raw_g`, `acc_x_g`, `acc_y_g`, `acc_z_g`, `gyro_dps`, `drop_detected`,
정답 `y_true_weight_g`, `y_angle_deg`, `y_sway_amp_deg`, `y_line_pull_g`, `y_flow_ml_per_h`, `y_motion`.
무게 신호만으로 흔들림을 추정하는 연구(자이로가 있는 장비와 무게 센서만 있는 장비의 비교 학습)에 맞춘 파일이다.

## 조건 범위

| | 사람 병원 | 동물병원 |
|---|---|---|
| 수액 | 19종 (식염수, 하트만, 포도당, 항생제 혼합, 만니톨, 영양수액, 알부민, HES, 혈액 등) | 13종 |
| 용량 | 50~1,500 mL | 50~1,000 mL, 목표 투여량이 백보다 적은 세션이 많다 |
| 세트 | 20 gtt/mL 81%, 60 gtt/mL 15%, 15 gtt/mL 4% | 60 gtt/mL 80%, 20 gtt/mL 20% |
| 조절 방식 | 롤러 클램프 71%, 다이얼식 29% | 롤러 클램프 60%, 다이얼식 40% |
| 장소 | 병동, 응급실, 주사실, 중환자실, 회복실 | 입원장, 집중치료 입원장, 수술실, 처치실 |
| 대상 | 성인, 고령, 소아 | 개 156, 고양이 94. 유지, 수술, 쇼크, 수혈 등 계획 8종 |
| 투여 시간 | 중앙값 186분, 최대 24시간 | 중앙값 367분, 최대 24시간 |

동물병원 수액 속도는 2024 AAHA 수액요법 지침의 범위를 따랐다 (유지량 개 60, 고양이 40 mL/kg/일. 쇼크 볼루스 개 15~20, 고양이 5~10 mL/kg. 마취 중 개 5, 고양이 3 mL/kg/h 안팎).

## 모델에 넣은 것

- **흔들림**: 수액백을 진자로 본다. 진폭 A(rad)로 흔들리면 수직 하중은 `무게 × (1 + A² cos 2φ)` 로 변한다. 무게 오차는 무게와 진폭 제곱에 비례하고 흔들림 주파수의 2배로 진동하며, 평균을 내면 사라진다. 보행이나 이동 중에는 수직 충격이 더해진다.
- **유속**: 수두(높이 + 백 안 수위 − 정맥압), 클램프 아래 튜브의 크리프, 온도에 따른 점도 변화, 자세 변화, 의료진 순회와 재조정, 처방 속도 변경, 카테터 굵기에 따른 최대 유량.
- **점도**: 롤러 클램프는 방울을 세어 맞추므로 처음 유속은 처방과 같다. 다이얼식 조절기는 눈금대로 맞추므로 점도가 높을수록 실제 유속이 낮다.
- **유량 사건**: 막힘, 꺾임, 조절기 풀림, 침윤, 관절이 굽어 생기는 자세성 막힘, 약물 혼합 주입.
- **센서**: 로드셀 잡음과 영점 오차, 느린 드리프트, 온도 드리프트, 횡축 간섭, ADC 튐, 값 누락, 점적 센서의 방울 누락과 이중 검출.

## 검증 결과

분할 간 세션 중복 없음, 세션별 행 수 일치, 약물 혼합이 없는 세션의 잔량 단조 감소를 확인했다.

흔들림 수준별 중앙값 (사람 병원 전체, 당김과 ADC 튐 구간 제외):

| 흔들림 수준 | 무게 표준편차 (g) | 순간 측정 오차 (g) | 30초 평균 오차 (g) | 자이로 RMS (도/초) | 무게-각속도² 상관 |
|---|---:|---:|---:|---:|---:|
| 0 (1° 미만) | 0.41 | 1.29 | 1.26 | 0.63 | 0.01 |
| 1 (1~5°) | 0.62 | 1.40 | 1.27 | 5.98 | 0.46 |
| 2 (5~15°) | 5.53 | 3.32 | 1.34 | 27.7 | 0.52 |
| 3 (15° 이상) | 25.8 | 15.6 | 1.46 | 78.2 | 0.80 |

기준 모델 성능 (부스팅 모델, test 분할):

| 지표 | 사람 병원 | 동물병원 |
|---|---:|---:|
| 상태 판별 macro-F1 | 0.961 | 0.885 |
| 무게 특징만으로 흔들림 수준 판별 macro-F1 | 0.891 | 0.874 |
| 남은 시간 평균 오차: gtt 공식 | 85.2분 | 143.9분 |
| 남은 시간 평균 오차: 처방 속도 기준 | 39.3분 | 75.6분 |
| 남은 시간 평균 오차: 모델 | 26.2분 | 55.7분 |
| 남은 시간 중앙 오차: gtt 공식 / 모델 | 14.7분 / 11.9분 | 39.9분 / 36.0분 |

사람 병원 수치는 25개 묶음 중 3개(학습 888천 행, 시험 243천 행)로 구한 값이다. 라벨은 규칙으로 정해지므로 상태 판별은 쉬운 과제에 속한다.

## 근거와 한계

- 공개된 수액 무게·흔들림 실측 데이터셋은 사람 병원과 동물병원 모두 찾지 못했다 (Kaggle, Zenodo, Mendeley Data, GitHub 검색). 그래서 전부 시뮬레이션으로 만들었다.
- 점도: 결정질 수액 1.07~1.12, 6% HES 2.77, 5% 알부민 1.86 mPa·s 와 알부민의 유속 저하 비율은 [수액 점도와 유량조절기 정확도 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC8901879/)의 검색 요약에서 가져왔다. 논문 본문은 네트워크 제한으로 열지 못했다.
- 그 밖의 수액 점도와 밀도, 방울 크기 보정, 용기 무게, 카테터 최대 유량은 일반적으로 알려진 범위의 근사값이다.
- 흔들림 진폭, 사건 빈도, 센서 잡음 크기는 실측이 아니라 가정이다. 실측 데이터로 이 값들을 맞춘 뒤 다시 생성해야 실제 장비에 쓸 수 있다.
- 방울 간격 지터와 초기 유속 저하 크기는 [He-thong-AI-Chuan-det](https://github.com/dinhhieu1st-debug/He-thong-AI-Chuan-det) 저장소의 실측 점적 기록 10개와 비교해 맞췄다. 그 데이터는 포함하지 않았다.
- 동물병원 세션 일부는 백 크기와 목표 투여량의 조합이 현실과 다를 수 있다 (예: 고양이 수혈에 450 mL 백).
- 이 데이터로 얻은 성능은 가상 데이터 기준이며 임상 성능이 아니다.

## 다시 만들기

저장소 맨 위 폴더에서 실행한다.

```bash
python dataset/generate_iv_dataset.py human 20000 human/csv
python dataset/generate_iv_dataset.py vet 250 vet
sh dataset/split_by_state.sh human "human/csv/human_2_full_30s_part*.csv" "human/csv/human_1_basic_10s_part*.csv" by_state/human
python dataset/split_raw_by_state.py "human/csv/human_1_basic_10s_part*.csv" "human/csv/human_3_raw_10hz_part*.csv" by_state/human/raw_10hz
```

같은 인자로 실행하면 같은 결과가 나온다. 사람 병원 20,000세션 생성에 4코어로 약 15분이 걸렸다.
