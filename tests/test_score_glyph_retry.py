from types import SimpleNamespace
import pytest
import cv2
import numpy as np
from src.score_glyph_retry import ScoreBalance, glyph, reread


def test_two_enclosed_holes_and_single_lower_eye() -> None:
    cell=np.zeros((102,64),np.uint8)
    cv2.rectangle(cell,(15,20),(48,68),255,-1)
    cv2.circle(cell,(31,33),6,0,-1)
    cv2.circle(cell,(31,55),7,0,-1)
    assert glyph(cell)==8
    cv2.circle(cell,(31,33),6,255,-1)
    assert glyph(cell)==6


def test_no_evidence_leaves_value() -> None:
    assert reread(np.zeros((106,344,3),np.uint8),8065)==8065


def test_formula_bonus_drop_and_duplicate_frames() -> None:
    state=ScoreBalance()
    state.accept(12,100)
    read=SimpleNamespace(valid=True,left=40,right=8,product=320)
    state.observe(read)
    state.observe(read)
    assert not state.inconsistent(25,424)
    assert not state.inconsistent(25,2524)
    assert state.inconsistent(25,8424)
    state.accept(25,424)
    assert state.products==0
    assert state.inconsistent(26,422)

def test_raw_score_and_digit_labels_use_the_same_glyph(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.image_free_digit import ImageFreeScoreOcr
    from src.score_glyph_retry import score_band
    image=np.zeros((1080,1920,3),np.uint8)
    cell=score_band(image,0)[:,280:344]
    cv2.rectangle(cell,(15,22),(48,70),(255,255,255),-1)
    cv2.circle(cell,(31,58),7,(0,0,0),-1)
    detail = (5, 0.9, (0,) * 7 + (5,), (0.9,) * 8)
    ocr = object.__new__(ImageFreeScoreOcr)
    monkeypatch.setenv("PUYO_SCORE_GLYPH_RETRY", "1")
    result = ocr._retry_score_detail(image, "1P", (0, 0), detail)
    assert result == (6, detail[1], (0,) * 7 + (6,), detail[3])


def test_balance_requests_image_only_on_unexplained_change(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import score_glyph_retry as retry
    calls=[]
    monkeypatch.setattr(retry,"score_band",lambda *_:None)
    def read(band: object, n: int) -> int:
        calls.append(n)
        return 6
    monkeypatch.setattr(retry,"reread",read)
    pipe=SimpleNamespace(publishing_ready=True,epoch=0)
    def tick(i: int, n: int) -> tuple:
        return retry.update(pipe,SimpleNamespace(index=i,image=None),(n,None),False,True)
    assert tick(0,10)==(10,None)
    assert tick(1,11)==(11,None)
    assert tick(2,5)==(6,None)
    assert calls==[5]
    assert tick(4,0)==(0,None)
