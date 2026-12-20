import numpy as np
import pytest

from mlops.statistics import compare_errors


def test_paired_comparison_is_reproducible():
    args = ([0, 0, 0, 0], [2, 2, 2, 2], [1, 1, 1, 1], ['a', 'a', 'b', 'c'])
    result = compare_errors(*args, repeats=1000)
    assert result == compare_errors(*args, repeats=1000)
    assert result['mae_improvement'] == 1
    assert result['ci_95_low'] == result['ci_95_high'] == 1
    assert result['listings'] == 3


def test_identical_models_and_invalid_input():
    result = compare_errors([1, 2], [2, 3], [2, 3], ['a', 'b'], repeats=100)
    assert result['permutation_p'] == 1
    assert result['ci_95_low'] == result['ci_95_high'] == 0
    with pytest.raises(ValueError):
        compare_errors([1, np.nan], [1, 1], [1, 1], ['a', 'b'])
