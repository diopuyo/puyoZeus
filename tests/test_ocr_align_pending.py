"""位置確定前の低信頼度得点を、既定OFFの旗で欠測にする。"""
from types import SimpleNamespace
import threading

import pytest

from src import image_free_digit
from src.ocr_auto_align import AutoAlign, HEALTHY_CONFIDENCE, REQUIRED_SUPPORT

LOW_DETAIL = (50, 0.638, (0, 0, 0, 0, 0, 0, 5, 0), (0.9,) * 8)


def test_default_preserves_existing_reading() -> None:
    assert AutoAlign().pending_detail('2P', LOW_DETAIL) == LOW_DETAIL


def test_pending_low_confidence_is_missing_but_preserves_formula_cells() -> None:
    result = AutoAlign(pending_guard=True).pending_detail('2P', LOW_DETAIL)
    assert result[0] is None
    assert result[1:] == LOW_DETAIL[1:]


def test_high_confidence_is_available_while_pending() -> None:
    detail = (50, HEALTHY_CONFIDENCE, LOW_DETAIL[2], LOW_DETAIL[3])
    assert AutoAlign(pending_guard=True).pending_detail('2P', detail) == detail


def test_confirmed_position_preserves_existing_confidence_gate() -> None:
    align = AutoAlign(pending_guard=True)
    align.sides['2P'].support = REQUIRED_SUPPORT
    assert align.pending_detail('2P', LOW_DETAIL) == LOW_DETAIL


def test_existing_missing_value_is_unchanged() -> None:
    detail = (None, 0.0, LOW_DETAIL[2], LOW_DETAIL[3])
    assert AutoAlign(pending_guard=True).pending_detail('2P', detail) == detail


@pytest.mark.parametrize('align_enabled', [False, True])
def test_pending_flag_requires_auto_alignment(monkeypatch: pytest.MonkeyPatch, align_enabled: bool) -> None:
    shared = SimpleNamespace(model={}, memo={}, lock=threading.Lock())
    monkeypatch.setattr(image_free_digit, '_shared_student', lambda path: shared)
    monkeypatch.setenv('PUYO_OCR_AUTO_ALIGN_PENDING', '1')
    monkeypatch.setenv('PUYO_OCR_AUTO_ALIGN', '1' if align_enabled else '0')
    ocr = image_free_digit.ImageFreeScoreOcr()
    if align_enabled:
        assert ocr._auto_align.pending_guard
    else:
        assert ocr._auto_align is None
