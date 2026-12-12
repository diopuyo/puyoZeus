"""同じ入力コマで実際に読んだ値を、配信が保持した得点から区別する。"""
from __future__ import annotations


def score_observation(raw: int | None, shown: int | None, last_read: int | None = None) -> dict:
    if raw is None:
        origin = "missing" if shown is None else "held" if shown == last_read else "unconfirmed"
    elif shown is None or shown == raw:
        origin = "observed"
    else:
        origin = "disagrees"
    return {"score_observed": raw, "score_origin": origin}


def from_frame(raw: tuple | None, index: int, sec: float, side: int, shown: int | None, last_read: int | None = None) -> dict:
    if raw is None or raw[:2] != (index, sec):
        return {"score_observed": None, "score_origin": "unavailable"}
    return score_observation(raw[2+side], shown, last_read)
