"""공통 코어. 실험 코드는 코어를 고치지 않고 아래 모듈을 조합해서 만든다.

    world    : 2D 토러스 격자, 자원 채널, 확산·재생, 이웃 검색
    genome   : 이름 붙은 구간으로 나뉜 실수 벡터, 돌연변이, 교차, 저장
    brain    : 고정 구조 작은 신경망 + 가소성(보상 조절 헤비안)
    develop  : 세포 격자 발생 엔진 (NCA), GPU 배치
    evolve   : GA, sep-CMA-ES, OpenAI-ES, 생태형 번식 도우미
    metrics  : 계통, 상호정보량
    io       : YAML 설정, 체크포인트, CSV
    runner   : 실행·기록·타임랩스·되감기·분기
"""
from .events import Event, EventLatch
from .experiment import STANDARD_TOOLS, MUTATION_PARAM, Experiment, Inspection, PanelSpec, Target
from .params import Param, build_config

__all__ = [
    "Event", "EventLatch", "Experiment", "Inspection", "PanelSpec", "Target", "Param", "build_config",
    "STANDARD_TOOLS", "MUTATION_PARAM",
]
