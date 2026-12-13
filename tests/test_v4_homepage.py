import numpy as np
import pytest

from src.config import CLASS_CODES, CLASS_NAMES
from src.v4_homepage import _probability_rows


def test_v4_probability_table_preserves_seven_class_order_and_full_names():
    probabilities={code:(i+1)/28 for i,code in enumerate(CLASS_CODES)}
    rows=_probability_rows({"probabilities":probabilities})
    assert tuple(rows["Code"])==tuple(code.upper() for code in CLASS_CODES)
    assert tuple(rows["Disease category"])==tuple(CLASS_NAMES[code] for code in CLASS_CODES)
    assert np.isclose(rows["Model score"].sum(),1.0)


@pytest.mark.parametrize("probabilities",[
    {"akiec":1.0},
    {code:1/8 for code in CLASS_CODES},
    {**{code:1/7 for code in CLASS_CODES},"mel":-0.1},
    {**{code:1/7 for code in CLASS_CODES},"nv":float("nan")},
])
def test_v4_probability_table_rejects_invalid_vectors(probabilities):
    with pytest.raises(ValueError,match="seven normalized"):
        _probability_rows({"probabilities":probabilities})
