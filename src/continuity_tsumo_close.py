"""連鎖をつなぐ旗 (PUYO_CHAIN_CONTINUITY) の時、連鎖が終わった後に組を操作しているのに記録が閉じない所を閉じる (W72 の残り、2026-11-23)。

連鎖をつなぐ旗は、記録を閉じる合図を「NEXT の動きを画像で確かめた時」と「おじゃまが上から降り始めた時」だけにし、
待ち時間で閉じる決まりを外している。NEXT の確かめを取りこぼすと、誤った小さな記録 (STABLE で始まる baseline) が
組を何度置いても閉じず、後の本物の連鎖がそこへつながって始まりの時刻が 1〜3 秒早くずれる
(video_c134_04 1P 50.67 秒: 得点 501 のまま組を 4 回置き、53.9 秒の本物の 2 連鎖が 50.67 秒の記録になった)。

自分の連鎖中は操作中の組が無い (user 伝授)。ただし本物の大連鎖の始まりの 0.06〜0.33 秒後にも TSUMO_FALL が
一瞬出るので、CHAIN・GRAVITY_SETTLE が QUIET_SEC 以上途切れた後の TSUMO_FALL だけで閉じる。
"""
from __future__ import annotations

from typing import Any

from src.board_state_machine import BoardState

SIDES = ("1P", "2P")
# 連鎖らしい状態が途切れてから、操作中の組を連鎖の終わりとみなすまでの秒数。
# 大連鎖の始まり直後の一瞬の TSUMO_FALL (0.06〜0.33 秒) より長く、組の 1 回の操作 (約 0.6 秒〜) より短い。
QUIET_SEC = 0.5
CHAINISH_STATES = (BoardState.CHAIN, BoardState.GRAVITY_SETTLE)


class TsumoChainClose:
    """側ごとに、最後に連鎖らしい状態だった時刻を持つ。"""

    def __init__(self) -> None:
        self._last_chainish: dict[str, float] = {side: float("-inf") for side in SIDES}

    def reset(self) -> None:
        """試合の境目で忘れる。"""
        for side in SIDES:
            self._last_chainish[side] = float("-inf")

    def should_close(self, side: str, state: Any, now: float, event: Any) -> bool:
        """毎コマ両側について呼ぶ。閉じるべき時だけ True。"""
        if state in CHAINISH_STATES:
            self._last_chainish[side] = now
            return False
        if event is None or state != BoardState.TSUMO_FALL:
            return False
        quiet_from = max(float(event.trigger_sec), self._last_chainish[side])
        return now - quiet_from >= QUIET_SEC
