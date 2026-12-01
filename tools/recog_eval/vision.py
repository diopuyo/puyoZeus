"""重い読み取りの実際の戻り値を記録する。追加の読取りはしない。"""
from __future__ import annotations

from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

from .storage import plain

METHODS = {
    '_reader': ('read_both_boards', 'read_board_hsv_only', 'read_both_boards_hsv'),
    '_score_ocr': ('read_side_detail', 'read_formula_side'),
    '_next_detector': ('detect_both',),
}


class VisionRecorder:
    def __init__(self, pipe: Any) -> None:
        self.pipe = pipe
        self.calls: list[dict] = []
        self.stack = ExitStack()

    def wrap(self, label: str, method: Any) -> Any:
        def record(*args: Any, **kwargs: Any) -> Any:
            result = method(*args, **kwargs)
            self.calls.append(dict(method=label, output=plain(result)))
            return result
        return record

    def __enter__(self) -> VisionRecorder:
        for attribute, methods in METHODS.items():
            owner = getattr(self.pipe, attribute, None)
            for name in methods:
                if owner is not None and hasattr(owner, name):
                    self.stack.enter_context(patch.object(owner, name,
                        self.wrap(attribute + '.' + name, getattr(owner, name))))
        return self

    def __exit__(self, *args: Any) -> None:
        self.stack.__exit__(*args)

    def take(self) -> list[dict]:
        result, self.calls = self.calls, []
        return result
