"""動画用OpenCVを認識用OpenCVと混ぜない、専用復号プロセス。"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def main() -> None:
    path, first, last, site = sys.argv[1:]
    if site:
        sys.path.insert(0, site)
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'復号用OpenCVで動画を開けない: {path}')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    header = dict(width=width, height=height, fps=cap.get(cv2.CAP_PROP_FPS),
                  frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cv2=cv2.__version__)
    sys.stdout.buffer.write((json.dumps(header)+'\n').encode('utf-8'))
    try:
        for index in range(int(last)):
            ok, frame = cap.read()
            if not ok:
                break
            if index >= int(first):
                sys.stdout.buffer.write(frame.tobytes())
    except BrokenPipeError:
        pass
    finally:
        cap.release()


if __name__ == '__main__':
    main()
