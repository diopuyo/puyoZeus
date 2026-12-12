"""両者の得点16桁が、暗転後に読める同じゼロ字形かを調べる。"""
import cv2
import numpy as np

WIDTH, HEIGHT = 960, 540
SCORE_X = (176, 625)
SCORE_Y, BAND_HEIGHT, BAND_WIDTH = 441, 30, 160
DIGITS, PITCH = 16, 20
MIN_CONTRAST = 3.0
MIN_SIMILARITY = 0.82


def visible_zero_pair(frame: np.ndarray) -> bool:
    height, width = frame.shape[:2]
    bands = []
    for x in SCORE_X:
        patch = frame[round(SCORE_Y*height/HEIGHT):round((SCORE_Y+BAND_HEIGHT)*height/HEIGHT),
                      round(x*width/WIDTH):round((x+BAND_WIDTH)*width/WIDTH)]
        if not patch.size:
            return False
        bands.append(patch)
    return visible_zero_bands(*bands)


def visible_zero_bands(left: np.ndarray, right: np.ndarray) -> bool:
    """両側の得点帯を同じ大きさにして、全16桁の字形を確認する。"""
    bands = [cv2.resize(p, (BAND_WIDTH, BAND_HEIGHT), interpolation=cv2.INTER_AREA) for p in (left, right)]
    gray = cv2.cvtColor(np.hstack(bands), cv2.COLOR_BGR2GRAY)
    glyphs = gray.reshape(BAND_HEIGHT, DIGITS, PITCH)[3:27,:,2:18].transpose(1,0,2)
    patches = glyphs.reshape(DIGITS,-1).astype(np.float32)
    patches -= patches.mean(axis=1,keepdims=True)
    if patches.std(axis=1).min() < MIN_CONTRAST:
        return False
    # 中央の穴と左右の筆画。単に16個がそっくりな背景だけでは採らない。
    mid = glyphs[:,7:14].astype(np.float32)
    if not np.all(np.minimum(mid[:,:,1:4].mean(axis=(1,2)),mid[:,:,12:15].mean(axis=(1,2)))
                  > mid[:,:,7:10].mean(axis=(1,2))):
        return False
    patches /= np.linalg.norm(patches,axis=1,keepdims=True)
    reference = patches.mean(axis=0)
    return bool((patches@reference).min() >= MIN_SIMILARITY*np.linalg.norm(reference))
