# final_project_sec3_ai_ml

## 신체 움직임을 활용한 게임 조작을 위한 행동 분류

MediaPipe Pose를 통해 추출한 3D 관절 좌표를 활용하여 Attack(공격), Defense(방어), Dodge(회피), Move(이동)의 네 가지 행동을 분류하는 프로젝트입니다.

기존 MLP 모델을 베이스라인으로 설정하고, 신체의 수평 이동 정보를 추가하여 행동 분류 성능의 변화를 비교하였습니다.

## 1. 실행 환경 및 라이브러리 설치

- 운영체제 : Windows 11
- Python : 3.12.10
- 주요 라이브러리 : PyTorch, MediaPipe, NumPy, Matplotlib, Viser

레포지토리를 다운로드한 후 requirements.txt가 위치한 폴더에서 다음 명령을 실행합니다.

```bash
pip install -r requirements.txt
```

라이브러리 설치 후 프로젝트 폴더로 이동합니다.

```bash
cd eunseolee_github_project
```

이후 모든 명령은 해당 프로젝트 폴더에서 실행합니다.

## 2. 데이터 구성

직접 촬영한 총 52개의 영상을 사용하였습니다.

| 행동 클래스 | 학습 및 검증 | 테스트 |
|---|---:|---:|
| Attack | 8 | 6 |
| Defense | 10 | 8 |
| Dodge | 8 | 4 |
| Move | 4 | 4 |
| 합계 | 30 | 22 |

학습 및 검증용 영상 30개는 학습용 23개와 검증용 7개로 분할하였습니다.

원본 영상은 포함하지 않았으며, 영상에서 추출한 키포인트 데이터(.npz)를 제공합니다.

- data/raw_keypoints : 학습 및 검증용 키포인트
- data/test_keypoints : 테스트용 키포인트
- data/dataset : 학습 및 검증 데이터셋

## 3. 모델 학습 및 실험 방법

원본 영상에서 키포인트를 추출하는 과정은 완료되어 있으므로 제공된 키포인트 데이터를 이용하여 재실행할 수 있습니다.

기본 실행 순서는 p1_2 → p2 → p3 → p4입니다.
본 프로젝트에서는 수평 이동 정보의 적용 및 비교 실험을 위해 p1_2_compare_horizontal_motion.py를 별도로 작성하였습니다. 해당 스크립트는 P2에서 생성한 데이터셋을 참조하여 모델 학습과 성능 비교를 수행하므로 아래 순서에 따라 실행합니다.

### 3.1 데이터셋 생성

```bash
python scripts/p2_create_dataset.py
```

30프레임 단위의 시퀀스를 생성하며, 15프레임 간격으로 슬라이딩 윈도우를 적용합니다.

### 3.2 베이스라인 모델 학습

```bash
python scripts/p3_train_mlp.py
```

### 3.3 베이스라인 분석

```bash
python scripts/p3_analyze_baseline.py
```

### 3.4 실험 1 - 수평 이동 정보 추가

```bash
python scripts/p1_2_compare_horizontal_motion.py --experiment 1
```

기존 관절 좌표를 사용하는 Baseline 모델과 수평 이동 정보를 추가한 MoveX 모델을 비교합니다.

### 3.5 실험 2 - 수평 이동 정보의 가중치 비교

```bash
python scripts/p1_2_compare_horizontal_motion.py --experiment 2
```

Baseline과 수평 이동 정보의 가중치를 각각 1.0, 2.0, 3.0으로 설정한 모델을 비교합니다.

기존 전처리, 데이터셋 생성 및 모델 학습 과정의 일부를 비교 실험 스크립트에 통합하여 동일한 조건에서 실험을 진행하였습니다.

최종 모델은 MoveX_2.0을 사용하였습니다.

## 4. 테스트 및 데모 실행 방법

학습된 모델과 테스트용 키포인트를 포함하였으므로 별도의 재학습 없이 테스트 및 시각화를 실행할 수 있습니다.

### 4.1 테스트 데이터 평가

```bash
python scripts/p4_evaluate_test.py
```

Baseline과 MoveX_2.0 모델의 영상 단위 및 시퀀스 단위 분류 성능을 비교합니다.

실행 결과는 results/test 폴더에 저장됩니다.

### 4.2 Viser를 활용한 3D 시각화

```bash
python scripts/p4_predict.py
```

실행 후 터미널에 출력되는 주소를 웹 브라우저에서 열면 3D 관절 움직임과 행동 분류 결과를 확인할 수 있습니다.

- Test video : 테스트 영상 선택
- Play : 재생 및 일시정지
- Position (%) : 재생 위치 조절
- Actual : 실제 행동 클래스
- Video prediction : 영상 전체의 예측 결과 및 예측 확률
- Window prediction : 현재 30프레임 구간의 예측 결과 및 예측 확률
- Window : 현재 시퀀스의 프레임 범위
- Window result : 현재 시퀀스의 정분류 및 오분류 여부

실행을 종료하려면 터미널에서 Ctrl+C를 입력합니다.

## 5. 실험 결과 요약

### 테스트 데이터 분류 정확도

| 평가 기준 | Baseline | MoveX_2.0 |
|---|---:|---:|
| 영상 단위 정확도 | 63.64% (14/22) | 77.27% (17/22) |
| 시퀀스 단위 정확도 | 60.92% (106/174) | 71.84% (125/174) |

### 클래스별 영상 단위 재현율

| 행동 클래스 | Baseline | MoveX_2.0 |
|---|---:|---:|
| Attack | 50.00% | 33.33% |
| Defense | 100.00% | 100.00% |
| Dodge | 75.00% | 75.00% |
| Move | 0.00% | 100.00% |

수평 이동 정보를 추가한 결과 Move 영상 4개를 모두 올바르게 분류하였으며, 전체 영상 단위 정확도와 시퀀스 단위 정확도가 향상되었습니다.

다만 Attack을 Defense로 오분류하는 사례가 증가하였으며, Move 동작 초기 및 Dodge 동작의 일부 구간에서도 오분류가 발생하였습니다.

## 6. 주요 폴더 구성

| 폴더 | 내용 |
|---|---|
| checkpoints | 기존 MLP 학습 모델 |
| data | 키포인트 및 데이터셋 |
| results/baseline | 베이스라인 분석 결과 |
| results/experiment1 | 수평 이동 정보 추가 실험 결과 |
| results/experiment2 | 가중치 비교 실험 결과 및 학습 모델 |
| results/test | 테스트 결과 및 혼동 행렬 |
| scripts | 데이터 처리, 학습, 실험 및 평가 코드 |
| utils | 시각화 관련 유틸리티 |
