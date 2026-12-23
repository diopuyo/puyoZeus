"""NEXT欄の白い縁を左右別々に照合し、共通の移動・等方拡縮を戻す。"""
from __future__ import annotations

import cv2
import numpy as np

SIZE = (1920, 1080)
MIRROR_X = 1915
IDENTITY = np.array((1., 0., 0.))
SIDES = (0, 1)
COARSE = 4
SEARCH_RADIUS = 128
SCALES = (.84, .92, 1., 1.08, 1.16)
RETRY_SEC = .2
CONTRAST = 45
SUPPORT = .68
FIT_RADIUS = 9
FIT_RESIDUAL = 1.8
# 白から地色へ入る境界。法線は探索する画素軸、傾きは直線の接線を表す。
RAILS = ((704, 185, 704, 285, 1, 0), (796, 180, 796, 244, -1, 0),
         (754, 343, 754, 389, 1, 0), (838, 302, 838, 404, -1, 0),
         (721, 144, 777, 158, 0, 1), (773, 415, 820, 428, 0, -1))
POINTS_PER_RAIL = 12
STENCIL_MARGIN = 12
NEAR_NATIVE_PX = 4.
MIN_SCALE, MAX_SCALE = .80, 1.20


def _landmarks(side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points, axes, normals = [], [], []
    for x0,y0,x1,y1,nx,ny in RAILS:
        start, end = np.array((x0,y0)), np.array((x1,y1))
        axis = np.array((nx,ny))
        normal = np.array((y1-y0,x0-x1), dtype=float)
        normal /= normal @ axis
        for point in np.linspace(start,end,POINTS_PER_RAIL):
            points.append(point)
            axes.append(axis)
            normals.append(normal)
    xy,axis,normal = np.array(points),np.array(axes),np.array(normals)
    if side:
        xy[:,0] = MIRROR_X-xy[:,0]
        axis[:,0] *= -1
        normal[:,0] *= -1
    return xy,axis,normal


LANDMARKS = tuple(_landmarks(side) for side in SIDES)
EDGE_OFFSETS = np.arange(-5., 5.25, .25)


def _edge_positions(image: np.ndarray, anchors: np.ndarray, axes: np.ndarray,
                    scale: float) -> tuple[np.ndarray, np.ndarray]:
    """同じ縁を1/4画素刻みで観測し、異なる配信ごとの元の縁形状を保持する。"""
    points = (anchors[:, None, :] + axes[:, None, :]*EDGE_OFFSETS[None, :, None]*scale).astype(np.float32)
    sampled = cv2.remap(np.asarray(image),points[:,:,0],points[:,:,1],cv2.INTER_LINEAR)
    brightness = sampled.min(axis=2).astype(float)
    contrast = np.maximum(brightness[:,:-1]-brightness[:,1:],0.)
    weights = contrast**2
    center = weights @ ((EDGE_OFFSETS[:-1]+EDGE_OFFSETS[1:])/2) / np.maximum(1.,weights.sum(axis=1))
    return anchors+axes*center[:,None]*scale, contrast.sum(axis=1)>CONTRAST


def _relative_fit(image: np.ndarray, reference: tuple, fit: np.ndarray) -> np.ndarray:
    xy, axes, normals, usable = reference
    target, clear = _edge_positions(image,xy*fit[0]+fit[1:],axes,fit[0])
    valid = clear & usable
    matrix = np.column_stack(((xy*normals).sum(axis=1),normals))
    values = (target*normals).sum(axis=1)
    for radius in (3.5, 1.5, .7, .4):
        valid &= abs(matrix@fit-values)<radius
        if valid.sum()<len(xy)*SUPPORT:
            break
        solution, _, rank, _ = np.linalg.lstsq(matrix[valid],values[valid],rcond=None)
        if rank != 3:
            break
        fit = solution
    return fit


def _samples(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    p=np.rint(xy).astype(np.int32)
    return image[p[...,1],p[...,0]].min(axis=-1).astype(np.int16)


def _support(image: np.ndarray, fit: np.ndarray, side: int) -> bool:
    xy,axis,_=LANDMARKS[side]
    at=xy*fit[0]+fit[1:]
    # 幅のある白縁の内側。片側が欠けたとき、反対側の信号で通さない。
    diff=_samples(image,at-axis*3)-_samples(image,at+axis*3)
    votes=(diff>CONTRAST).reshape(len(RAILS),POINTS_PER_RAIL).mean(axis=1)
    return bool(np.mean(votes)>=SUPPORT and min(votes[-2:])>=.5)


def _kernel(side: int, scale: float) -> tuple[np.ndarray,np.ndarray]:
    xy,axis,_=LANDMARKS[side]
    center=xy.mean(axis=0)
    at=(xy-center)*scale/COARSE
    origin=np.floor(at.min(axis=0))-STENCIL_MARGIN//COARSE
    size=np.ceil(at.max(axis=0)-origin).astype(int)+STENCIL_MARGIN//COARSE+1
    weights=np.zeros(tuple(size[::-1]),np.float32)
    for sign in (-1,1):
        p=np.rint(at-origin+sign*axis).astype(int)
        np.add.at(weights,(p[:,1],p[:,0]),-sign/len(p))
    return weights,center+origin*COARSE


KERNELS = tuple(tuple(_kernel(side,s) for s in SCALES) for side in SIDES)


def _coarse_crop(image: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    xy=LANDMARKS[side][0]
    low=(np.floor((xy.min(axis=0)-SEARCH_RADIUS)/COARSE)*COARSE).astype(int)
    high=(xy.max(axis=0)+SEARCH_RADIUS).astype(int)
    crop=image[low[1]:high[1]:COARSE,low[0]:high[0]:COARSE].min(axis=2).astype(np.float32)
    return crop,low


def _coarse(image: np.ndarray, side: int) -> np.ndarray | None:
    crop,low=_coarse_crop(image,side)
    xy=LANDMARKS[side][0]
    best,fit=0.,None
    for scale,(weights,origin) in zip(SCALES,KERNELS[side]):
        _,value,_,pos=cv2.minMaxLoc(cv2.matchTemplate(crop,weights,cv2.TM_CCORR))
        if value>best:
            best=value
            center=xy.mean(axis=0)
            shift=np.array(pos)*COARSE+low-origin+center*(1-scale)
            fit=np.r_[scale,shift]
    return fit if best>CONTRAST else None


def _equations(image: np.ndarray, fit: np.ndarray, side: int) -> tuple[np.ndarray,np.ndarray]:
    xy,axes,normals=LANDMARKS[side]
    at=xy*fit[0]+fit[1:]
    offsets=np.arange(-FIT_RADIUS,FIT_RADIUS+1)
    line=at[:,None,:]+axes[:,None,:]*offsets[None,:,None]
    diff=_samples(image,line-axes[:,None,:])-_samples(image,line+axes[:,None,:])
    peaks=diff.argmax(axis=1)
    ok=diff.max(axis=1)>CONTRAST
    # 最大勾配近傍の重心を実際に参照した画素上で求める。
    neighborhood=abs(np.arange(len(offsets))[None,:]-peaks[:,None])<=2
    weights=np.maximum(diff,0)*neighborhood
    measured=(np.rint(line)*weights[:,:,None]).sum(axis=1)/np.maximum(weights.sum(axis=1)[:,None],1)
    # 各縁は位置を法線方向だけ拘束する。
    matrix=np.column_stack(((xy*normals).sum(axis=1),normals))
    return matrix[ok],(measured*normals).sum(axis=1)[ok]


def _fit(image: np.ndarray, guesses: list[np.ndarray]) -> np.ndarray | None:
    samples=[_equations(image,g,side) for side,g in enumerate(guesses)]
    a=np.vstack([v[0] for v in samples])
    b=np.concatenate([v[1] for v in samples])
    minimum=int(2*len(LANDMARKS[0][0])*SUPPORT)
    if len(a)<minimum:
        return None
    for radius in (FIT_RADIUS, FIT_RESIDUAL*2, FIT_RESIDUAL):
        fit=np.linalg.lstsq(a,b,rcond=None)[0]
        keep=abs(a@fit-b)<=radius
        a,b=a[keep],b[keep]
        if len(a)<minimum:
            return None
    fit=np.linalg.lstsq(a,b,rcond=None)[0]
    if not MIN_SCALE<=fit[0]<=MAX_SCALE:
        return None
    if max(abs(fit[1:]))>SEARCH_RADIUS+max(SIZE)*(MAX_SCALE-1):
        return None
    if not all(_support(image,fit,s) for s in SIDES):
        return None
    return fit


class SceneAlignment:
    def __init__(self) -> None:
        self.native: np.ndarray | None=None
        self.fit=IDENTITY.copy()
        self.transform=IDENTITY.copy()
        self.visible=(False,False)
        self.next_search=float('-inf')
        self.reference: tuple | None = None

    def normalize(self, image: np.ndarray, now: float) -> np.ndarray | None:
        self.visible=tuple(_support(image,self.fit,s) for s in SIDES)
        if not all(self.visible) or self.native is None:
            if now<self.next_search:
                return None
            self.next_search=now+RETRY_SEC
            guesses=[self.fit,self.fit] if all(self.visible) else [_coarse(image,s) for s in SIDES]
            if any(g is None for g in guesses):
                return None
            fit=_fit(image,guesses)
            if fit is None:
                return None
            self._set_fit(fit, image)
            self.visible=(True,True)
        elif self.reference is not None:
            self._track_nearby(image)
        self.next_search=float('-inf')
        if np.array_equal(self.transform,IDENTITY):
            return image
        scale,x,y=self.transform
        inverse=np.array(((scale,0,x),(0,scale,y)))
        return cv2.warpAffine(np.asarray(image),inverse,SIZE,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)

    def _set_fit(self, fit: np.ndarray, image: np.ndarray) -> None:
        xy=np.vstack([s[0] for s in LANDMARKS])
        near_native=np.max(abs(xy*(fit[0]-1.)+fit[1:]))<NEAR_NATIVE_PX
        if self.native is None or (near_native and np.array_equal(self.native,IDENTITY)):
            self.native=fit.copy() if near_native else IDENTITY.copy()
        self.fit=fit
        scale=fit[0]/self.native[0]
        self.transform=np.r_[scale,fit[1:]-scale*self.native[1:]]
        if near_native and self.reference is None:
            self.transform=IDENTITY.copy()
            axes=np.vstack([v[1] for v in LANDMARKS])
            normals=np.vstack([v[2] for v in LANDMARKS])
            edges,usable=_edge_positions(image,xy*fit[0]+fit[1:],axes,fit[0])
            self.reference=edges,axes,normals,usable
        elif self.reference is not None:
            self._track_nearby(image)

    def _track_nearby(self, image: np.ndarray) -> None:
        """白縁の幅より小さい移動も検出し、安定時は元画素をそのまま使う。"""
        fit=_relative_fit(image,self.reference,self.transform)
        bounds=np.array(((270.,150.),(1650.,955.)))
        if np.max(abs(bounds*(fit[0]-1)+fit[1:])) < .5:
            self.transform=IDENTITY.copy()
        else:
            self.transform=fit
