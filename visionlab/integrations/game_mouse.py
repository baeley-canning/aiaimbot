"""Hold-to-track relative mouse control for a selected Windows game window."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from math import expm1, isfinite

from visionlab.tracking.base import PREDICT_SECONDS


MAX_AIM_RESPONSE = 50
_INITIAL_RESPONSE = 8.0
_RAMP_THRESHOLD = 8.0
_COARSE_SCALE = 4.0  # pixels/count, where nearest-count rounding alone can leave a multi-pixel error


class _MouseInput(ctypes.Structure):
    _fields_ = (
        ("dx", ctypes.c_int32), ("dy", ctypes.c_int32), ("data", ctypes.c_uint32),
        ("flags", ctypes.c_uint32), ("time", ctypes.c_uint32), ("extra", ctypes.c_size_t),
    )


class _Input(ctypes.Structure):
    # MOUSEINPUT occupies the largest member of INPUT's union.
    _fields_ = (("type", ctypes.c_uint32), ("mouse", _MouseInput))


class _SidAndAttributes(ctypes.Structure):
    _fields_ = (("sid", wintypes.LPVOID), ("attributes", wintypes.DWORD))


def _process_integrity(pid: int | None) -> int | None:
    kernel = ctypes.WinDLL("kernel32")
    security = ctypes.WinDLL("advapi32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = wintypes.DWORD, wintypes.BOOL, wintypes.DWORD
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    security.OpenProcessToken.argtypes = wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)
    security.GetTokenInformation.argtypes = (
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    )
    security.GetSidSubAuthorityCount.argtypes = (wintypes.LPVOID,)
    security.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
    security.GetSidSubAuthority.argtypes = wintypes.LPVOID, wintypes.DWORD
    security.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)

    process = kernel.GetCurrentProcess() if pid is None else kernel.OpenProcess(0x1000, False, pid)
    if not process:
        return None
    token = wintypes.HANDLE()
    try:
        if not security.OpenProcessToken(process, 0x0008, ctypes.byref(token)):
            return None
        size = wintypes.DWORD()
        security.GetTokenInformation(token, 25, None, 0, ctypes.byref(size))  # TokenIntegrityLevel
        if size.value < ctypes.sizeof(_SidAndAttributes):
            return None
        data = ctypes.create_string_buffer(size.value)
        if not security.GetTokenInformation(token, 25, data, size.value, ctypes.byref(size)):
            return None
        sid = _SidAndAttributes.from_buffer(data).sid
        count = security.GetSidSubAuthorityCount(sid) if sid else None
        if not count or not count[0]:
            return None
        rid = security.GetSidSubAuthority(sid, count[0] - 1)
        return rid[0] if rid else None
    finally:
        if token.value:
            kernel.CloseHandle(token)
        if pid is not None:
            kernel.CloseHandle(process)


class GameMouse:
    def __init__(self, user32=None):
        self.api = user32 if user32 is not None else ctypes.WinDLL("user32")
        if user32 is None:
            self.api.GetForegroundWindow.restype = wintypes.HWND
            self.api.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
            self.api.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
            self.api.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
            self.api.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
            self.api.GetAsyncKeyState.restype = wintypes.SHORT
            self.api.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int)
            self.api.SendInput.restype = wintypes.UINT
        self.window = None
        self.window_pid = None
        self.last_delta: tuple[int, int] | None = None
        self._integrity_level = _process_integrity if user32 is None else None
        self._integrity_status: str | None = None
        self._reset_response()

    def _reset_response(self):
        self._track_id: int | None = None
        self._residual = (0.0, 0.0)
        self._last_sent = (0, 0)
        self._response_limit = _INITIAL_RESPONSE

    def bind(self, window, pid=None):
        self.window = window
        self.window_pid = pid
        self.last_delta = None
        self._integrity_status = None
        self._reset_response()
        if window and self._integrity_level is not None:
            target_pid = wintypes.DWORD()
            self.api.GetWindowThreadProcessId(window, ctypes.byref(target_pid))
            if pid is None:
                self.window_pid = target_pid.value
            ours = self._integrity_level(None)
            theirs = self._integrity_level(target_pid.value) if target_pid.value else None
            if ours is None or theirs is None:
                self._integrity_status = "Game window integrity unknown"
            elif ours < theirs:
                self._integrity_status = "Game window has higher integrity"

    def activation_status(self, hold_key: int) -> str | None:
        if not self.window:
            return "Select a game window"
        if self.api.GetForegroundWindow() != self.window:
            return "Waiting for game focus"
        if self.window_pid is not None:
            pid = wintypes.DWORD()
            self.api.GetWindowThreadProcessId(self.window, ctypes.byref(pid))
            if pid.value != self.window_pid:
                return "Reselect the game window"
        if self._integrity_status is not None:
            return self._integrity_status
        if not self.api.GetAsyncKeyState(hold_key) & 0x8000:
            return "Waiting for hold key"
        return None

    def update(self, offset, monitor, hold_key, gain, elapsed, *, age_seconds=0.0, pixels_per_count=1.0,
               track_id: int | None = None, observed: bool = True, prediction_age_seconds: float | None = None) -> str:
        self.last_delta = None
        blocked = self.activation_status(hold_key)
        if blocked is not None:
            self._reset_response()
            return blocked
        if track_id != self._track_id:
            self._reset_response()
            self._track_id = track_id
        if not 0 <= age_seconds <= 0.12:
            return "Waiting for a fresh frame"
        if offset is None:
            return "No observed track in radius"
        if not observed and (prediction_age_seconds is None or not 0 <= prediction_age_seconds < PREDICT_SECONDS):
            return "Prediction expired"
        if not isfinite(pixels_per_count) or pixels_per_count <= 0:
            return "Invalid camera scale"
        if not isfinite(gain) or gain < 0 or not isfinite(elapsed):
            return "Invalid aim response or elapsed time"
        rect = wintypes.RECT()
        origin = wintypes.POINT()
        if not self.api.GetClientRect(self.window, ctypes.byref(rect)) or not self.api.ClientToScreen(
            self.window, ctypes.byref(origin)
        ):
            return "Game window unavailable"
        cx = monitor["left"] + monitor["width"] / 2
        cy = monitor["top"] + monitor["height"] / 2
        x, y = cx + offset[0] - origin.x, cy + offset[1] - origin.y
        if not (0 <= x < rect.right and 0 <= y < rect.bottom):
            return "Track outside game window"
        elapsed = max(elapsed, 0)
        # Build up the response over fresh observations so the first movement
        # doesn't jump far enough to lose the associated tracks.
        response = min(gain, self._response_limit) if gain > _RAMP_THRESHOLD else gain
        if observed:
            self._response_limit = min(MAX_AIM_RESPONSE, self._response_limit * 2 ** (min(elapsed, .05) / 0.12))
        elif prediction_age_seconds is not None:
            response *= 0.40 * (1 - prediction_age_seconds / PREDICT_SECONDS)
        fraction = min(.85, -expm1(-response * elapsed))
        error_x, error_y = x - rect.right / 2, y - rect.bottom / 2
        counts_x = error_x * fraction / pixels_per_count
        counts_y = error_y * fraction / pixels_per_count
        coarse = pixels_per_count >= _COARSE_SCALE
        if coarse:
            counts_x += self._residual[0]
            counts_y += self._residual[1]
        if not isfinite(counts_x) or not isfinite(counts_y):
            return "Aim correction is out of range"
        dx, dy = round(counts_x), round(counts_y)
        if not (-2**31 <= dx < 2**31 and -2**31 <= dy < 2**31):
            return "Aim correction is out of range"
        if not coarse:
            # A one-count reversal inside the same angular step can oscillate.
            if dx * self._last_sent[0] < 0 and abs(error_x) < pixels_per_count:
                dx = 0
            if dy * self._last_sent[1] < 0 and abs(error_y) < pixels_per_count:
                dy = 0
        residual = (counts_x - dx, counts_y - dy) if coarse else (0.0, 0.0)
        if not (dx or dy):
            self._residual = residual
            return "Offset below one mouse count"
        self.last_delta = dx, dy
        if hasattr(self.api, "SendInput"):
            event = _Input(0, _MouseInput(dx, dy, 0, 1, 0, 0))
            if self.api.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
                return "Move rejected by Windows"
            status = "Move queued by Windows"
        else:
            self.api.mouse_event(1, dx, dy, 0, 0)
            status = "Move requested"
        self._residual = residual
        self._last_sent = (dx or self._last_sent[0], dy or self._last_sent[1])
        return status
