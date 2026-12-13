"""Producer-consumer async foreground Win32 frame grabber with post-action freshness and hit-rate telemetry."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import threading
import time as wall_time

import cv2
import numpy as np

from maapetit.agent.img_types import Frame


class FastWin32Grabber:
    """Async double-buffered foreground Win32 client grabber (~30+ FPS vs ~120ms AgentServer TCP IPC).

    Continuously captures the foreground game window on a daemon thread using a reusable
    CreateDIBSection buffer and publishes `(seq, start_ts, end_ts, frame)`.
    - When no camera turn occurred (`after_ts == 0.0`), returns the freshest buffer in `< 1 ms`.
    - When a camera turn occurred (`after_ts > 0.0`), waits up to `timeout` (default `0.095s`,
      well above one ~29ms BitBlt cycle yet below a 120ms IPC round-trip) for a frame whose
      capture finished cleanly after `after_ts`, preventing both stale pre-turn double-turns
      and needless TCP IPC fallbacks.
    """

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    def __init__(self, hwnd: int | None) -> None:
        self._hwnd = hwnd if (os.name == "nt" and hwnd and hwnd > 0) else None
        self._hdc_src = None
        self._hdc_mem = None
        self._hbmp = None
        self._old = None
        self._arr: Frame | None = None
        self._size = (0, 0)
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._latest_frame: Frame | None = None
        self._latest_start_ts = 0.0
        self._latest_end_ts = 0.0
        self._latest_seq = 0
        self._last_consumed_seq = 0
        self._thread: threading.Thread | None = None
        self.fast_hits = 0
        self.ipc_fallbacks = 0
        if self._hwnd is not None:
            self._user32 = ctypes.windll.user32
            self._gdi32 = ctypes.windll.gdi32
            try:
                self._user32.SetProcessDPIAware()
            except Exception:
                pass
            self._user32.GetForegroundWindow.restype = wintypes.HWND
            self._user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            self._user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
            self._user32.GetDC.argtypes = [wintypes.HWND]
            self._user32.GetDC.restype = wintypes.HDC
            self._user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
            self._gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
            self._gdi32.CreateCompatibleDC.restype = wintypes.HDC
            self._gdi32.CreateDIBSection.argtypes = [
                wintypes.HDC,
                ctypes.c_void_p,
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
                wintypes.HANDLE,
                wintypes.DWORD,
            ]
            self._gdi32.CreateDIBSection.restype = wintypes.HBITMAP
            self._gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
            self._gdi32.SelectObject.restype = wintypes.HGDIOBJ
            self._gdi32.BitBlt.argtypes = [
                wintypes.HDC,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.HDC,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.DWORD,
            ]
            self._gdi32.BitBlt.restype = wintypes.BOOL
            self._gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
            self._gdi32.DeleteDC.argtypes = [wintypes.HDC]
            self._thread = threading.Thread(target=self._producer_loop, name="beach-fast-grab", daemon=True)
            self._thread.start()

    @property
    def active(self) -> bool:
        return self._hwnd is not None and not self._stop.is_set()

    def _free_gdi(self) -> None:
        if self._hdc_mem is not None and self._old is not None:
            try:
                self._gdi32.SelectObject(self._hdc_mem, self._old)
            except Exception:
                pass
        if self._hbmp is not None:
            try:
                self._gdi32.DeleteObject(self._hbmp)
            except Exception:
                pass
        if self._hdc_mem is not None:
            try:
                self._gdi32.DeleteDC(self._hdc_mem)
            except Exception:
                pass
        if self._hdc_src is not None:
            try:
                self._user32.ReleaseDC(0, self._hdc_src)
            except Exception:
                pass
        self._hdc_src = self._hdc_mem = self._hbmp = self._old = None
        self._arr = None
        self._size = (0, 0)

    def _alloc(self, w: int, h: int) -> bool:
        self._free_gdi()
        hdc_src = self._user32.GetDC(0)
        if not hdc_src:
            return False
        hdc_mem = self._gdi32.CreateCompatibleDC(hdc_src)
        if not hdc_mem:
            self._user32.ReleaseDC(0, hdc_src)
            return False
        bmi = self._BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(self._BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bits = ctypes.c_void_p()
        hbmp = self._gdi32.CreateDIBSection(hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not hbmp or not bits.value:
            self._gdi32.DeleteDC(hdc_mem)
            self._user32.ReleaseDC(0, hdc_src)
            return False
        old = self._gdi32.SelectObject(hdc_mem, hbmp)
        self._hdc_src = hdc_src
        self._hdc_mem = hdc_mem
        self._hbmp = hbmp
        self._old = old
        self._size = (w, h)
        self._arr = np.ctypeslib.as_array((ctypes.c_uint8 * (h * w * 4)).from_address(bits.value)).reshape(h, w, 4)
        return True

    def _grab_once(self) -> Frame | None:
        if self._hwnd is None:
            return None
        try:
            if self._user32.GetForegroundWindow() != self._hwnd:
                return None
            rect = wintypes.RECT()
            if not self._user32.GetClientRect(self._hwnd, ctypes.byref(rect)):
                return None
            w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
            if w < 320 or h < 180:
                return None
            pt = wintypes.POINT(0, 0)
            if not self._user32.ClientToScreen(self._hwnd, ctypes.byref(pt)):
                return None
            if (w, h) != self._size or self._arr is None:
                if not self._alloc(w, h):
                    return None
            assert self._arr is not None
            if not self._gdi32.BitBlt(self._hdc_mem, 0, 0, w, h, self._hdc_src, pt.x, pt.y, 0x00CC0020):
                return None
            if (w, h) == (1280, 720):
                bgr = self._arr[:, :, :3].copy()
            else:
                bgr = cv2.resize(self._arr[:, :, :3], (1280, 720), interpolation=cv2.INTER_NEAREST)
            # Reject black/invalid GDI frames so caller falls back safely to MaaFW FramePool.
            if float(bgr[::16, ::16].std()) < 2.0:
                return None
            return bgr
        except Exception:
            return None

    def _producer_loop(self) -> None:
        try:
            while not self._stop.is_set():
                start_ts = wall_time.monotonic()
                frame = self._grab_once()
                end_ts = wall_time.monotonic()
                if frame is not None:
                    with self._cond:
                        self._latest_frame = frame
                        self._latest_start_ts = start_ts
                        self._latest_end_ts = end_ts
                        self._latest_seq += 1
                        self._cond.notify_all()
                else:
                    self._stop.wait(0.020)
        finally:
            self._free_gdi()

    def grab(self, *, after_ts: float = 0.0, timeout: float = 0.095) -> Frame | None:
        """Return the freshest double-buffered frame captured after `after_ts` (<1ms when idle)."""
        if self._hwnd is None or self._stop.is_set():
            return None
        deadline = wall_time.monotonic() + max(0.015, float(timeout))
        with self._cond:
            while True:
                now = wall_time.monotonic()
                if self._latest_frame is not None and (now - self._latest_end_ts) <= 0.18:
                    # If caller turned camera (`after_ts > 0`), accept a frame whose BitBlt finished
                    # cleanly after the turn (post-turn render), avoiding both stale frames and timeouts.
                    fresh_enough = (
                        (self._latest_seq > self._last_consumed_seq and self._latest_end_ts >= after_ts + 0.006)
                        if after_ts > 0.0
                        else (self._latest_seq > self._last_consumed_seq)
                    )
                    if fresh_enough:
                        self._last_consumed_seq = self._latest_seq
                        self.fast_hits += 1
                        return self._latest_frame
                rem = deadline - now
                if rem <= 0.0 or self._stop.is_set():
                    break
                self._cond.wait(timeout=rem)
            # Last-chance accept if producer delivered a very recent frame while waiting.
            if self._latest_frame is not None and (wall_time.monotonic() - self._latest_end_ts) <= 0.10:
                if after_ts <= 0.0 or self._latest_end_ts >= after_ts:
                    self._last_consumed_seq = self._latest_seq
                    self.fast_hits += 1
                    return self._latest_frame
        self.ipc_fallbacks += 1
        return None

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
        self._latest_frame = None
