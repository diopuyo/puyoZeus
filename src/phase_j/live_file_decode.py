"""ファイル再生専用。FFmpeg が出した同じ表示コマから整数 PTS と BGR を読む。"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import json
from pathlib import Path
from queue import SimpleQueue
import re
import subprocess
from threading import Thread
from typing import Any, Iterator

import numpy as np

from .live_source import NATIVE_SIZE, RECOGNITION_HZ

WIDTH, HEIGHT = NATIVE_SIZE
CHANNELS = 3
FRAME_BYTES = WIDTH * HEIGHT * CHANNELS
TIME_BASE = re.compile(r"config in time_base:\s*(\d+/\d+)")
FRAME_PTS = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s")
COLOR_FILTER = "scale=1920:1080:out_color_matrix=bt709,format=yuv420p,scale=in_color_matrix=bt601,format=bgr24"


class FileDecoder:
    def __init__(self, path: Path) -> None:
        info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                        "-show_entries", "stream=r_frame_rate,time_base", "-of", "json", str(path)])
        stream = json.loads(info)["streams"][0]
        rate = Fraction(stream["r_frame_rate"])
        if rate <= 0:
            raise ValueError(f"入力周波数が不正 {rate}")
        self.stride = max(1, round(rate / RECOGNITION_HZ))
        self.unit = Fraction(stream["time_base"])
        vf = f"select=not(mod(n\\,{self.stride})),showinfo=checksum=0,{COLOR_FILTER}"
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info", "-copyts",
               "-threads", "2", "-i", str(path), "-map", "0:v:0", "-an", "-vf", vf,
               "-filter_threads", "1", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.stamps: SimpleQueue[Any] = SimpleQueue()
        self.errors: deque[str] = deque(maxlen=8)
        self.thread = Thread(target=self._timestamps, daemon=True)
        self.thread.start()

    def _timestamps(self) -> None:
        unit = None
        try:
            for line in self.process.stderr:
                msg = line.decode("utf8", errors="replace")
                if "Parsed_showinfo_" not in msg:
                    self.errors.append(msg.strip())
                    continue
                header, frame = TIME_BASE.search(msg), FRAME_PTS.search(msg)
                if header:
                    unit = Fraction(header[1])
                if frame:
                    self.stamps.put((int(frame[1]), int(frame[2]), unit))
        finally:
            self.stamps.put(None)

    def frames(self) -> Iterator[tuple[int, np.ndarray]]:
        index, previous = 0, None
        while True:
            raw = self.process.stdout.read(FRAME_BYTES)
            if not raw:
                if self.process.wait() or self.stamps.get() is not None:
                    raise OSError("FFmpeg の画素数と時刻数が不一致 " + " ".join(self.errors))
                return
            stamp = self.stamps.get()
            if len(raw) != FRAME_BYTES or stamp is None or stamp[0] != index or stamp[2] != self.unit:
                raise ValueError(f"FFmpeg のコマまたは時刻が不正 {index}: {stamp}")
            pts = stamp[1]
            if previous is not None and pts <= previous:
                raise ValueError(f"表示順のPTSが逆転または重複 {previous}, {pts}")
            yield pts, np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, CHANNELS)
            previous, index = pts, index + 1

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
        self.process.stdout.close()
        self.process.wait()
        self.thread.join()
        self.process.stderr.close()
