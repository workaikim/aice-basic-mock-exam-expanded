# AICE BASIC 실전 모의고사 확장판

AIDU 화면을 브라우저로 옮긴 60분 실전 연습 환경입니다(연습용, 비공식).

이 저장소는 [workaikim/aice-basic-mock-exam](https://github.com/workaikim/aice-basic-mock-exam)의 확장판입니다. 원본의 회차 3–12는 그대로 두고 회차 13–15(실전형 C)를 더했습니다. 풀이 기록과 입장 표시는 원본과 섞이지 않도록 브라우저 저장소에서 `aicebasicx` 접두어를 씁니다.

- 실행: `python -m http.server` 후 http://localhost:8000
- 테스트: `node --test tests/js/core.test.js tests/js/grade.test.js tests/js/learn.test.js`, `python -X utf8 -I -m pytest tests/py`
- 배포: JS·CSS를 고쳤으면 `exam.html`의 `?v=` 값을 모두 새 값으로 바꿉니다. 파일을 새로 만들었으면 같은 곳의 import map에도 추가합니다(`learn.test.js`가 빠진 파일을 찾아 줍니다).

## 틀린 풀이도 끝까지 진행되는 방식

문항 설정과 같은 학습은 미리 계산한 값(`ml.json`, `dl.json`, `knn.json`)을 그대로 보여 줍니다. 그 밖의 설정은 브라우저 안의 학습 엔진(`assets/js/core/learn.js`, 워커에서 실행)이 실제로 학습해 다른 결과를 냅니다. 저장한 모델은 설정과 가공 내역만 보관하고, 시뮬레이션·예측할 때 같은 모델을 다시 학습합니다. 느린 PC를 위해 줄인 계산은 `learn.js` 맨 위에 적어 두었습니다.

## 회차 구성

회차 하나가 `tools/exams/rNN.py` 파일 하나이고, 파일 이름의 NN이 곧 회차 번호(`rounds/roundN/`)입니다.

| 회차 | 그룹 | 내용 |
|---|---|---|
| 3–7 | 교재 실전형 A | 와이즈교육 교재 실전 모의고사 1~5회의 15문항을 1:1로 옮김 |
| 8–12 | 교재 실전형 B | 이패스 교재 실전 모의고사 1~5회의 15문항을 1:1로 옮김 |
| 13 | 실전형 C | 편의점 신상 간식 품절 시간 예측(회귀). 문장과 데이터를 자체 제작 |
| 14 | 실전형 C | 원전 부품 품질검사 결과 예측(분류). 문장과 데이터를 자체 제작 |
| 15 | 실전형 C | 공장 에너지 사용량 예측(회귀). 문장과 데이터를 자체 제작. 데이터는 배포한 energy.csv 보관본을 그대로 씀 |

실전형 C의 딥러닝 결과는 드롭아웃을 실제로 적용하는 작은 신경망(`tools/nn.py`)으로 계산합니다. 회차 14는 이웃 수를 바꾼 K Nearest Neighbor 결과(`knn.json`)도 함께 둡니다.

교재형 회차의 각 문항은 **교재의 같은 번호 문항이 묻는 내용과 조건(사용 화면, 컬럼 역할, 가공 방법, 학습 설정, 선택 모델)을 그대로** 따릅니다. 데이터는 시드를 고정해 새로 생성했고, 문장은 새로 썼습니다. 리포가 공개 상태라 교재 문항 원문이나 수치는 옮기지 않습니다. 실제 AIDU에서 그대로는 풀 수 없는 교재 지시(예: 실수형 컬럼을 Hue로 쓰기)는 같은 과제를 풀 수 있도록 컬럼 형식만 바꿨습니다.

회차 모듈에 들어가는 것:
- `INFO`: 라벨, 그룹, 출처
- `META`: 제목, 유형, 타깃, 파일, 상황, 컬럼 설명
- `TRAIN`: 가공 순서(`process_ops`), 머신러닝 설정(`ml`), 딥러닝 설정(`dl`), 재학습 변형(`dl_extra`), 시뮬레이션 입력(`sims`)
- `gen()`: 데이터 생성
- `questions(ctx)`: 문항 정의. 정답은 data.csv와 사전계산된 학습 결과에서 자동으로 계산합니다.

## 데이터 재생성

```
python -X utf8 -I tools/gen_data.py [회차...]      # data.csv · meta.json · train.json · rounds/index.json
python -X utf8 -I tools/precompute.py [회차...]    # ml.json · dl.json · (회차 14) knn.json · tests/fixtures/keys_rN.json
python -X utf8 -I tools/answer_key.py [회차...]    # questions.json
python -X utf8 -I tools/export_fixtures.py         # JS↔pandas 일치 테스트용 픽스처
```

회차 번호를 생략하면 등록된 전체 회차를 처리합니다. `-I`를 붙이면 PYTHONIOENCODING이 무시되므로 `-X utf8`을 함께 씁니다.
