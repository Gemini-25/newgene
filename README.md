# 생명의 도약 (코드명 `leaps`)

생명 역사의 네 가지 큰 도약 — **학습, 다세포, 발생, 언어** — 을 격자 세계에서 하나씩 재현하고,
그 과정을 실시간으로 지켜보는 윈도우용 파이썬 프로그램입니다. (설계 명세서: 프로젝트 B)

| 실험 | id | 방식 | 보는 것 |
|---|---|---|---|
| 1-1 Hinton·Nowlan 재현 | `e1hn` | 세대형 GA | 학습이 진화를 이끄는 볼드윈 효과 (1↑, ?↓) |
| 1 학습 능력의 진화 (먹이 학습) | `e1` | 세대형 GA | 환경이 빨리 바뀌면 학습이 진화, 안정되면 본능으로 굳음 |
| 2 다세포 생물의 탄생 | `e2` | 생태형 | 포식·침강·공공재 압력 아래 군체와 생식/체세포 분업 |
| 3 인공 배아 발생 | `e3` | 세대형 sep-CMA-ES / OpenAI-ES | 세포 하나에서 목표 모양이 자라고, 다치면 다시 자람 |
| 4 언어의 탄생 | `e4` | 생태형 | 경보 신호에 뜻이 생기고 섬마다 방언이 갈라짐 |
| 합체 A 다세포 + 배아 | `fa` | 생태형 | 군체가 발생 규칙으로 자랄 때 더 나은 몸 구조가 나오는가 |
| 합체 B 학습 + 언어 | `fb` | 생태형 | 타고난 경보음과 배운 어휘 중 무엇이 이기는가 |

## 설치 (윈도우 PC, 파이썬 3.11 이상)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -e .[plot,dev]
```

NVIDIA GPU 가 있으면 배아 실험(e3)과 합체 A 를 GPU 로 돌릴 수 있습니다. CUDA 판 PyTorch 를 설치하세요
(GPU 가 없거나 PyTorch 가 없으면 자동으로 CPU 로 돕니다).

```bat
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

연산 장치를 강제하려면 환경 변수 `LEAPS_BACKEND` 를 `numpy` / `torch` / `cuda` 중 하나로 둡니다.

## 실행

```bat
leaps                      :: 실시간 관찰 화면 (실험은 화면에서 고른다)
leaps gui e2 --preset predation
leaps list                 :: 실험과 프리셋 목록
```

`leaps` 명령이 안 잡히면 `python -m leaps` 로 같은 일을 합니다.

### 화면에서 할 수 있는 일
- **속도 조절**: 일시정지, 한 스텝, 1배속~최대, 다음 사건까지 빨리 감기. 시뮬레이션은 백그라운드 프로세스에서 최대 속도로 돌고 화면은 따로 60fps 로 그립니다.
- **사건 알림**: 실험이 정한 사건(예: 첫 군체 등장)이 나면 알림이 뜨고 아래 타임라인에 표시됩니다. 표시를 누르면 그 시점으로 갑니다.
- **타임랩스·되감기**: 타임라인을 끌어 과거로 가고, 그 시점부터 다시 돌리면 갈라진 기록(분기)으로 따로 저장됩니다.
- **개체 들여다보기**: 개체나 군체를 누르면 유전자 구간 막대, 뇌 활성, 조상 계통, 나이·에너지를 보여주고, 따라가기 카메라를 켤 수 있습니다.
- **직접 개입**: 먹이 붓, 포식자 투입, 지우개, 장벽 그리기, 돌연변이율 실시간 조절. 모든 개입은 사건으로 기록되어 되감기에도 남습니다.
- **조정 슬라이더**: 조정할 값은 전부 화면에 있습니다. 구조가 바뀌는 값(격자 크기 등)은 재시작 버튼으로 적용합니다. 잘 된 설정은 '프리셋 저장'으로 남깁니다(`~/.leaps/presets/`).

### 배치 실행 (검증용)

```bat
leaps run e1 --preset quick --seeds 10 --jobs 4     :: 결과: results/e1-quick/ (시드별 CSV, summary.yaml, summary.png)
leaps run e2 --preset predation --steps 5000 --set predator_k=6
leaps run --config results/e1-quick/seed3/config.yaml   :: 시드 + 설정 파일(+개입 기록)로 완전히 재현
leaps smoke                                          :: 모든 실험 헤드리스 1000스텝(세대형 20세대) 스모크 테스트
leaps check e1                                       :: 현상 목표 검증 (조정 단계용)
```

## 구조

```
leaps/
  core/          공통 코어 — 모든 실험이 공유하고, 실험 코드는 코어를 고치지 않는다
    world.py       2D 토러스 격자, 자원 채널, 확산·재생, 반경 이웃 검색
    genome.py      이름 붙은 구간으로 나뉜 실수 벡터 (합체 = 구간 이어 붙이기)
    brain.py       고정 구조 작은 신경망 + 가소성 (Δw_ij = η_ij · r · x_i · y_j)
    develop.py     세포 격자 발생 엔진(NCA), 여러 개체를 GPU 에서 한 번에
    evolve.py      세대형(GA, sep-CMA-ES, OpenAI-ES)과 생태형(에너지 기반 번식·사망)
    metrics.py     계통, 상호정보량, 분포
    io.py          YAML 설정, 시드, CSV, 체크포인트, 사용자 프리셋
    runner.py      실행·기록·타임랩스·되감기·분기 (화면과 CLI 가 같이 씀)
    experiment.py  실험 계약 (조정값·프리셋·패널·사건·들여다보기·개입)
  experiments/   실험 4개 (+ 데모)
  fusion/        합체 A·B
  viewer/        실시간 관찰 화면 (PySide6 + pyqtgraph)
  testing.py     실험 계약 검사 = 기능 완료 기준의 자동 테스트
  cli.py         명령줄
tests/
```

## 테스트

```bat
python -m pytest -q                       :: 전체
python -m pytest tests/test_contract.py -k e2 -q   :: 실험 하나의 기능 완료 기준
```

기능 완료 기준(명세 '기능 완료 기준')은 `leaps/testing.py` 의 계약 검사로 자동 확인합니다:
헤드리스 1000스텝/20세대 무오류, 같은 시드+설정 → 같은 결과, 모든 조정값 반영(구조 값은 재시작),
사건 감지기가 낮춘 기준(test 프리셋)에서 각각 발동, 되감기·들여다보기·직접 개입 동작, GPU 없을 때 CPU 전환.

현상 조정(현상이 실제로 나오도록 값을 맞추는 일)은 다음 단계입니다 — 순서는 학습 → 다세포 → 언어 → 배아.
각 실험의 현상 목표는 `targets()` 로 선언되어 있어 `leaps check <실험>` 으로 검증합니다.
