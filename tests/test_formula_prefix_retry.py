from types import SimpleNamespace

import numpy as np
import pytest

from src.formula_prefix_retry import retry_multiplier
from src.score_ocr import FormulaReadResult


def formula(multiplier: int) -> FormulaReadResult:
    return FormulaReadResult(True, 40, multiplier, 40 * multiplier, 1.0, None)


def test_valid_multiplier_does_not_touch_pixels() -> None:
    raw = formula(64)
    assert retry_multiplier(None, None, "1P", raw) is raw


@pytest.mark.parametrize(("alternates", "expected"), [
    ([64, 4, 64], 64), ([64, 4, 4], None), ([64, 224, 224], None),
    ([32, 32, 4], None), ([4, 4, 4], None),
])
def test_prefix_requires_unambiguous_pixel_support(
        monkeypatch: pytest.MonkeyPatch, alternates: list[int], expected: int | None) -> None:
    readings = iter(formula(v) for v in alternates)
    roi = np.zeros((100, 360, 3), np.uint8)
    monkeypatch.setattr("src.formula_missing_retry.retry_inputs", lambda *args: [roi] * len(alternates))
    ocr = SimpleNamespace(_predict_digit_cells=lambda cells: ((), ()), _assemble_digits=lambda *args: (),
                          _match_mult_cell=lambda *args: 1.0, _parse_formula=lambda *args: next(readings))
    observed = retry_multiplier(ocr, roi, "1P", formula(4))
    assert observed.right == expected
    assert observed.valid == (expected is not None)
    assert observed.reject_reason == ("multiplier_prefix_unreadable" if expected is None else None)
