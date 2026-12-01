"""Windows/WSL の資源の門と PC1 の実行ロック。"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Iterator

GIB = 1024 ** 3
MEMORY_MIN_GIB = 6
DISK_MIN_GIB = 10
WAIT_SECONDS = 30


def available_memory() -> float:
    if os.name != 'nt':
        lines = Path('/proc/meminfo').read_text().splitlines()
        return int(next(s for s in lines if s.startswith('MemAvailable:')).split()[1]) * 1024 / GIB
    import ctypes
    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in
            ('total', 'available', 'total_page', 'available_page', 'total_virtual',
             'available_virtual', 'extended')]
    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.available / GIB


def check() -> dict:
    disk = Path('C:/') if os.name == 'nt' else Path('/mnt/c' if Path('/mnt/c').exists() else '/')
    free = shutil.disk_usage(disk).free / GIB
    if free < DISK_MIN_GIB:
        raise RuntimeError(f'{disk} 空き {free:.2f} GiB < {DISK_MIN_GIB} GiB')
    while available_memory() < MEMORY_MIN_GIB:
        time.sleep(WAIT_SECONDS)
    return dict(memory_gib=available_memory(), disk_gib=free)


def restrict(cpus: int, offset: int = 0) -> list[int]:
    if cpus < 1 or offset < 0:
        raise ValueError('cpus は1以上')
    if os.name != 'nt':
        selected = sorted(os.sched_getaffinity(0))[offset:offset+cpus]
        if len(selected) != cpus:
            raise RuntimeError('指定CPU数を確保できない')
        os.sched_setaffinity(0, selected)
        return selected
    import ctypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    handle = kernel.GetCurrentProcess()
    current, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(current), ctypes.byref(system)):
        raise ctypes.WinError()
    available = [i for i in range(ctypes.sizeof(current) * 8) if current.value & (1 << i)]
    selected = available[offset:offset+cpus]
    if len(selected) != cpus:
        raise RuntimeError('指定CPU数を確保できない')
    if not kernel.SetProcessAffinityMask(handle, sum(1 << i for i in selected)):
        raise ctypes.WinError()
    return selected


def wait_for_legacy_replay() -> None:
    """既存ジョブありなら終了する。Python待機同士の相互待ちを避ける。"""
    if os.name != 'nt':
        return
    script = "$p=Get-CimInstance Win32_Process | Where-Object { " + (
        "$_.Name -match 'python|ffmpeg' -and $_.CommandLine -match 'codex_jobs' -and "
        "$_.CommandLine -notmatch 'recog_eval_harness|tools.recog_eval' }; "
        "@($p).Count")
    count = int(subprocess.check_output(['powershell', '-NoProfile', '-Command', script], text=True).strip())
    if count:
        raise RuntimeError(f'既存の重い処理あり: {count}プロセス。Pythonを終了し、終了後に別出力先で再試行')


@contextmanager
def replay_lock(root: Path, machine: str) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'PC1_REPLAY.lock'
    if machine == 'pc2':
        yield
        return
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        wait_for_legacy_replay()
        yield
    finally:
        lock.unlink()
