"""固定30Hz。切り抜きの先頭から復号し、seekの丸め違いを避ける。"""
from __future__ import annotations

import math
import json
from pathlib import Path
import subprocess
import sys
from typing import Iterator, Any

TARGET_FPS = 30
FRAME_SIZE = (1920, 1080)


def bounds(clip: dict) -> tuple[int, int, int]:
    fps = clip['fps_value']
    first = round(clip['start_seconds'] * fps)
    last = round(clip['end_seconds'] * fps)
    return first, last, round(fps / TARGET_FPS)


def frames(clip: dict) -> Iterator[tuple[int, float, Any]]:
    import cv2
    import numpy as np
    first, last, stride = bounds(clip)
    expected = len(range(first, last, stride))
    count = 0
    process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).with_name('decode.py')),
        clip['path'], str(first), str(last), clip.get('decoder_site', '')], stdout=subprocess.PIPE)
    try:
        header = json.loads(process.stdout.readline())
        if abs(header['fps'] - clip['fps_value']) > 0.01:
            raise ValueError('動画fpsと目次のfpsが不一致 (1/1)')
        size = header['width'] * header['height'] * 3
        for index in range(first, last):
            data = process.stdout.read(size)
            if len(data) != size:
                # ごく短い末尾欠けだけ許す。途中欠け/大幅不足は停止。
                missing = expected - count
                if missing > max(1, math.ceil(TARGET_FPS * 0.2)):
                    raise RuntimeError(f'復号不足: {count}/{expected}、欠け{missing}コマ')
                break
            if (index - first) % stride:
                continue
            frame = np.frombuffer(data, dtype=np.uint8).reshape(header['height'], header['width'], 3)
            if frame.shape[1::-1] != FRAME_SIZE:
                frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
            count += 1
            yield index, index / clip['fps_value'], frame
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
        process.wait()
