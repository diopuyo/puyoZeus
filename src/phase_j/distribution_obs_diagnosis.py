"""入力待ちの間に OBS の映像ソースを読み取り、設定の案内を作る。"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from src import production_config
from .distribution_obs import ObsClient, VIRTUAL_CAMERA_SOURCE_WARNING

if TYPE_CHECKING:
    import numpy as np
    from .distribution_runtime import DistributionRuntime

FLAG = 'PUYO_OBS_SOURCE_DIAGNOSIS'
WAIT_SECONDS = 3
POLL_SECONDS = 1
INTERVAL_SECONDS = 10
SOCKET_TIMEOUT_SECONDS = .75
PROBE_BUDGET_SECONDS = 4
SCREEN_SIZE = (1920, 1080)
SCREEN_QUALITY = 85
UNIFORM_SAMPLE_SIZE = (96, 54)
UNIFORM_PERCENTILES = (5, 95)
UNIFORM_COLOR_RANGE = 12
DEVICE_PROPERTY = 'video_device_id'
DEVICE_KIND = 'dshow_input'
VIDEO_KINDS = frozenset((DEVICE_KIND, 'av_capture_input', 'game_capture', 'window_capture', 'monitor_capture'))
COLOR_FILTER_KINDS = frozenset(('color_filter', 'color_key_filter', 'chroma_key_filter', 'clut_filter',
                               'hdr_tonemap_filter'))
WAIT_REASONS = frozenset(('not_game', 'no_puyo_screen', 'no_input', 'unavailable'))

# OBS の VCamOutputType。保存キー type2 はこの列挙値をそのまま使う。
VCAM_SCENE_OUTPUT = 1
VCAM_SOURCE_OUTPUT = 2

MESSAGES = {
    'missing_device': (
        'OBS の「{source}」が使う機器が見つかりません。ソースのプロパティで機器を選び直してください。 / '
        'OBS source “{source}” points to a missing device. Select the device again in the source properties.'),
    'duplicate_device': (
        'OBS の{names_ja}が同じ機器を使っています。映像を出すソースを 1 つにしてください。 / '
        'OBS sources {names_en} use the same device. Use only one source for this device.'),
    'blank_source': (
        '仮想カメラの出力先「{source}」に映像が映っていません。OBS の仮想カメラの歯車 →「ソース」→「{other}」を選んでください。 / '
        'OBS Virtual Camera receives no picture from “{source}”. Choose Virtual Camera gear → Source → “{other}”.'),
    'blank_source_without_game': (
        '仮想カメラの出力先「{source}」に映像が映っていません。ゲーム機の出力、キャプチャーボードの接続、OBS のソースの機器を確かめてください。 / '
        'OBS Virtual Camera receives no picture from “{source}”. Check the console output, the capture card connection, and the device selected in the OBS source.'),
    'color_filter': (
        '仮想カメラの出力先「{source}」で色を変えるフィルター{names_ja}が有効です。フィルターをオフにしてください。 / '
        'Turn off {names_en} in the filters for OBS Virtual Camera source “{source}”. These filters change the video colors.'),
}


class ReadRequest(Protocol):
    def __call__(self, kind: str, **data: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Finding:
    kind: str
    message: str


@dataclass
class BlankSourceHistory:
    """直前の問い合わせで単色と分かったコレクション名とソース名。"""

    target: tuple[str, str] | None = None


def enabled() -> bool:
    return os.getenv(FLAG, str(int(production_config.OBS_SOURCE_DIAGNOSIS))) == '1'


def _name(value: str) -> str:
    # 既存の日英区切りと改行がソース名の一部にある場合も、文を切らない。
    return ' '.join(value.splitlines()).replace(' / ', ' ／ ')


def _names(values: list[str]) -> dict[str, str]:
    return dict(names_ja='、'.join(f'「{_name(name)}」' for name in values),
                names_en=', '.join(f'“{_name(name)}”' for name in values))


def _finding(kind: str, **names: str) -> Finding:
    return Finding(kind, MESSAGES[kind].format(**names))


def _device_findings(read: ReadRequest, sources: dict[str, str]) -> list[Finding]:
    missing: list[Finding] = []
    assigned: dict[str, list[str]] = defaultdict(list)
    for name, kind in sources.items():
        if kind != DEVICE_KIND:
            continue
        settings = read('GetInputSettings', inputName=name).get('inputSettings', {})
        device = settings.get(DEVICE_PROPERTY)
        if not isinstance(device, str) or not device:
            continue
        assigned[device].append(name)
        choices = read('GetInputPropertiesListPropertyItems', inputName=name,
                       propertyName=DEVICE_PROPERTY).get('propertyItems')
        if isinstance(choices, list) and not any(
                item.get('itemValue') == device and item.get('itemEnabled', True) for item in choices):
            missing.append(_finding('missing_device', source=_name(name)))
    return missing + [_finding('duplicate_device', **_names(names))
                      for names in assigned.values() if len(names) > 1]


def _collection_camera(path: Path, directory: Path, name: str, exact: bool) -> dict[str, Any] | None:
    try:
        if path.resolve(strict=True).parent != directory:
            return None
        collection = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError, RuntimeError):
        return None
    if not isinstance(collection, dict) or collection.get('name', name if exact else None) != name:
        return None
    camera = collection.get('virtual-camera')
    return camera if isinstance(camera, dict) else {}


def _virtual_camera(read: ReadRequest, scenes_dir: Path | None, deadline: float) -> tuple[str, dict[str, Any]] | None:
    if scenes_dir is None:
        appdata = os.getenv('APPDATA')
        if not appdata:
            return None
        scenes_dir = Path(appdata) / 'obs-studio' / 'basic' / 'scenes'
    name = read('GetSceneCollectionList').get('currentSceneCollectionName')
    if not isinstance(name, str) or not name:
        return None
    try:
        directory = scenes_dir.resolve()
        exact = None if re.search(r'[<>:"/\\|?*\x00-\x1f]', name) else directory / f'{name}.json'
        # OBS は表示名と別の保存名を付けることがある。保存したコレクション名で照合する。
        paths = chain((exact,) if exact else (), (path for path in directory.glob('*.json') if path != exact))
        for path in paths:
            if time.monotonic() >= deadline:
                break
            camera = _collection_camera(path, directory, name, path == exact)
            if camera is not None:
                return name, camera
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def _screenshot(read: ReadRequest, name: str) -> np.ndarray | None:
    import cv2
    import numpy as np

    width, height = SCREEN_SIZE
    response = read('GetSourceScreenshot', sourceName=name, imageFormat='jpg',
                    imageWidth=width, imageHeight=height, imageCompressionQuality=SCREEN_QUALITY)
    data = response.get('imageData')
    if not isinstance(data, str):
        return None
    try:
        image = base64.b64decode(data.partition(',')[2], validate=True)
        if image:
            return cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (ValueError, cv2.error):
        pass
    return None


def _uniform(frame: np.ndarray) -> bool:
    import cv2
    import numpy as np

    sample = cv2.resize(frame, UNIFORM_SAMPLE_SIZE, interpolation=cv2.INTER_AREA).reshape(-1, 3)
    low, high = np.percentile(sample, UNIFORM_PERCENTILES, axis=0)
    return bool(np.all(high - low <= UNIFORM_COLOR_RANGE))


def _visible_alternative(read: ReadRequest, sources: list[str]) -> tuple[str | None, bool]:
    visible = False
    verifier = None
    for name in sources:
        frame = _screenshot(read, name)
        if frame is None or _uniform(frame):
            continue
        visible = True
        try:
            if verifier is None:
                from .live_device import PuyoScreenVerifier
                verifier = PuyoScreenVerifier()
            if verifier(frame):
                return name, True
        except Exception:
            # 判定器を読み込めない場合も、単色かどうかの観測は使える。
            pass
    return None, visible


def _filter_finding(read: ReadRequest, target: str) -> Finding | None:
    filters = read('GetSourceFilterList', sourceName=target).get('filters', [])
    names = [item['filterName'] for item in filters if item.get('filterEnabled')
             and re.sub(r'_v[0-9]+$', '', item.get('filterKind', '')) in COLOR_FILTER_KINDS]
    return _finding('color_filter', source=_name(target), **_names(names)) if names else None


def _output_findings(read: ReadRequest, sources: dict[str, str], scenes_dir: Path | None,
                     deadline: float, confirm_blank: Callable[[tuple[str, str]], bool]) -> list[Finding]:
    output = _virtual_camera(read, scenes_dir, deadline)
    if output is None:
        return []
    collection, camera = output
    mode = camera.get('type2') or camera.get('type')
    if type(mode) is not int:
        return []
    if mode == VCAM_SCENE_OUTPUT:
        return [Finding('scene_output', VIRTUAL_CAMERA_SOURCE_WARNING)]
    target = camera.get('source')
    if mode != VCAM_SOURCE_OUTPUT or not isinstance(target, str) or not target:
        return []
    color = _filter_finding(read, target)
    alternatives = [name for name in sources if name != target]
    frame = _screenshot(read, target) if alternatives else None
    findings: list[Finding] = []
    if frame is not None and _uniform(frame) and confirm_blank((collection, target)):
        game_source, visible = _visible_alternative(read, alternatives)
        if game_source is not None:
            findings.append(_finding('blank_source', source=_name(target), other=_name(game_source)))
        elif visible:
            message = MESSAGES['blank_source_without_game'].format(source=_name(target))
            findings.append(Finding('blank_source', message))
    if color:
        findings.append(color)
    return findings


def diagnose(port: int, password: str, *, scenes_dir: Path | None = None,
             blank_history: BlankSourceHistory | None = None) -> tuple[Finding, ...]:
    """短い期限の範囲で読み取り、失敗した観測は案内に使わない。"""
    previous_blank = blank_history.target if blank_history is not None else None
    if blank_history is not None:
        # 接続失敗やスクリーンショットの欠測でも連続確認をリセットする。
        blank_history.target = None

    def confirm_blank(target: tuple[str, str]) -> bool:
        if blank_history is not None:
            blank_history.target = target
        return previous_blank == target

    deadline = time.monotonic() + PROBE_BUDGET_SECONDS
    try:
        client = ObsClient(port, password, timeout=SOCKET_TIMEOUT_SECONDS)
    except Exception:
        return ()

    def read(kind: str, **data: Any) -> dict[str, Any]:
        if time.monotonic() < deadline:
            try:
                return client.request(kind, **data)
            except Exception:
                pass
        return {}

    try:
        inputs = read('GetInputList').get('inputs', [])
        sources = {item['inputName']: kind for item in inputs
                   if (kind := item.get('unversionedInputKind') or item.get('inputKind')) in VIDEO_KINDS}
        return tuple(_device_findings(read, sources)
                     + _output_findings(read, sources, scenes_dir, deadline, confirm_blank))
    except Exception:
        return ()
    finally:
        try:
            client.close()
        except Exception:
            pass


class ObsSourceDiagnosis:
    """映像の探索とは別のスレッドで、待機が続いたときだけ問い合わせる。"""

    def __init__(self, runtime: DistributionRuntime) -> None:
        self.runtime = runtime
        self._key: tuple[int, str, str] | None = None
        self._since = self._last_probe = float('-inf')
        self._published: tuple[tuple[int, str, str] | None, tuple[Finding, ...]] = (None, ())
        self._blank_history = BlankSourceHistory()

    def _request(self) -> tuple[int, str, str] | None:
        rt = self.runtime
        settings = rt.settings
        if not settings.get('obs_enabled') or rt.stopping or rt.finished.is_set() or rt.error:
            return None
        if rt.child and rt.child.poll() is None:
            reason = rt.latest.get('display', {}).get('input_status')
        else:
            probe = rt.input_probe
            reason = probe.get('reason')
            if reason == 'waiting' and rt.autostart_waiting:
                devices = probe.get('devices', [])
                reason = devices[0]['reason'] if devices else 'no_input'
        if reason in WAIT_REASONS:
            return settings['obs_port'], settings['obs_password'], reason
        return None

    def current(self) -> tuple[Finding, ...]:
        key, findings = self._published
        return findings if findings and self._request() == key else ()

    def decorate(self, probe: dict[str, Any]) -> dict[str, Any]:
        findings = self.current()
        if not findings:
            return probe
        return dict(probe, message=findings[0].message, obs_source_diagnosis=[asdict(row) for row in findings])

    def tick(self, now: float) -> None:
        key = self._request()
        if key != self._key:
            self._key, self._since = key, now
            self._published = (None, ())
            self._blank_history.target = None
        if key is None or now - self._since < WAIT_SECONDS or now - self._last_probe < INTERVAL_SECONDS:
            return
        self._last_probe = now
        findings = diagnose(key[0], key[1], blank_history=self._blank_history)
        if self._request() != key:
            self._published = (None, ())
            self._blank_history.target = None
            return
        previous = self._published
        self._published = key, findings
        if findings and self._published != previous:
            self._log(findings)

    def _log(self, findings: tuple[Finding, ...]) -> None:
        # ソース名や機器の住所、接続情報は記録しない。
        kinds = ', '.join(dict.fromkeys(row.kind for row in findings))
        try:
            with (self.runtime.logs / 'runtime.log').open('a', encoding='utf-8') as log:
                log.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} obs_source_diagnosis {kinds}\n')
        except OSError:
            pass

    def run(self) -> None:
        while not self.runtime.finished.wait(POLL_SECONDS):
            try:
                self.tick(time.monotonic())
            except Exception:
                self._published = (None, ())
                self._blank_history.target = None
