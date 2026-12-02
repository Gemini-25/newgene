"""모든 등록 실험에 대해 실험 계약(기능 완료 기준)을 검사한다.

아직 구현되지 않은(불러올 수 없는) 실험은 건너뛴다. 실험 하나만: pytest tests/test_contract.py -k e2
"""
import pytest

from leaps import testing
from leaps.core.registry import EXPERIMENTS, get_experiment


def _cls(exp_id):
    try:
        return get_experiment(exp_id)
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"{exp_id} 아직 없음: {exc}")


@pytest.mark.parametrize("exp_id", list(EXPERIMENTS))
@pytest.mark.parametrize("check", [name for name, _ in testing.ALL_CHECKS])
def test_contract(exp_id, check):
    cls = _cls(exp_id)
    fn = dict(testing.ALL_CHECKS)[check]
    fn(exp_id, cls)
