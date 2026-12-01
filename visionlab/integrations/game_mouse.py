"""Hold-to-track relative mouse control for a selected Windows game window."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from math import expm1, isfinite


MAX_AIM_RESPONSE = 50
_INITIAL_RESPONSE = 8.0


class _MouseInput(ctypes.Structure):
    _fields_ = (
        ("dx", ctypes.c_int32), ("dy", ctypes.c_int32), ("data", ctypes.c_uint32),
        ("flags", ctypes.c_uint32), ("time", ctypes.c_uint32), ("extra", ctypes.c_size_t),
    )


class _Input(ctypes.Structure):
    # MOUSEINPUT occupies the largest member of INPUT's union.
    _fields_ = (("type", ctypes.c_uint32), ("mouse", _MouseInput))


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
        self._response_limit = _INITIAL_RESPONSE

    def bind(self, window, pid=None):
        self.window = window
        self.window_pid = pid
        self._response_limit = _INITIAL_RESPONSE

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
        if not self.api.GetAsyncKeyState(hold_key) & 0x8000:
            return "Waiting for hold key"
        return None

    def update(self, offset, monitor, hold_key, gain, elapsed, *, age_seconds=0.0, pixels_per_count=1.0) -> str:
        self.last_delta = None
        blocked = self.activation_status(hold_key)
        if blocked is not None:
            self._response_limit = _INITIAL_RESPONSE
            return blocked
        if age_seconds > 0.12:
            return "Waiting for a fresh frame"
        if offset is None:
            return "No observed track in radius"
        if not isfinite(pixels_per_count) or pixels_per_count <= 0:
            return "Invalid camera scale"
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
        elapsed = min(max(elapsed, 0), 0.05)
        # Build up the response over fresh observations so the first movement
        # doesn't jump far enough to lose the associated tracks.
        response = min(gain, self._response_limit)
        self._response_limit = min(MAX_AIM_RESPONSE, self._response_limit * 2 ** (elapsed / 0.12))
        step = min(elapsed, 1 / 30) if gain > _INITIAL_RESPONSE else elapsed
        fraction = -expm1(-response * step)
        dx = round((x - rect.right / 2) * fraction / pixels_per_count)
        dy = round((y - rect.bottom / 2) * fraction / pixels_per_count)
        if not (dx or dy):
            return "Offset below one mouse count"
        self.last_delta = dx, dy
        if hasattr(self.api, "SendInput"):
            event = _Input(0, _MouseInput(dx, dy, 0, 1, 0, 0))
            sent = self.api.SendInput(1, ctypes.byref(event), ctypes.sizeof(event))
            return "Move accepted by Windows" if sent == 1 else "Move rejected by Windows"
        self.api.mouse_event(1, dx, dy, 0, 0)
        return "Move requested"
