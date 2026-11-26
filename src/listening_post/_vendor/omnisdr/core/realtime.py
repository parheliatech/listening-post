from __future__ import annotations

import atexit
import ctypes
import os
import sys

_WEBENGINE_FLAGS = (
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
    "--disable-background-media-suspend",
    "--disable-ipc-flooding-protection",
    "--disable-hang-monitor",
    "--disable-features="
    "CalculateNativeWinOcclusion,"
    "WebContentsOcclusion,"
    "IntensiveWakeUpThrottling,"
    "QuickIntensiveTimerThrottling,"
    "TimerThrottlingForBackgroundTabs,"
    "ThrottleDisplayNoneAndVisibilityHiddenCrossOriginIframes,"
    "UseEcoQoSForBackgroundProcess",
    "--autoplay-policy=no-user-gesture-required",
)

_PROCESS_TUNED = False
_TIMER_ACTIVE = False
_PROTECTED_CHILD_PIDS: set[int] = set()


def configure_qt_webengine_environment() -> None:
    """
    Evita que Chromium/QtWebEngine congele WebAudio o temporizadores cuando
    la ventana está minimizada o cubierta por otras aplicaciones.
    Debe llamarse antes de crear QApplication / QtWebEngine.
    """
    existing = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "").split()
    for flag in _WEBENGINE_FLAGS:
        if flag not in existing:
            existing.append(flag)
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = " ".join(existing)


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [
        ("Version", ctypes.c_uint32),
        ("ControlMask", ctypes.c_uint32),
        ("StateMask", ctypes.c_uint32),
    ]


def _apply_realtime_process_policy(k32, proc_handle) -> None:
    """Aplica prioridad ABOVE_NORMAL y desactiva Power Throttling / EcoQoS en un proceso."""
    from ctypes import wintypes

    above_normal_priority_class = 0x00008000
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    k32.SetPriorityClass(proc_handle, above_normal_priority_class)

    state = _PowerThrottlingState(1, 1, 0)
    process_power_throttling = 4
    if hasattr(k32, "SetProcessInformation"):
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetProcessInformation.restype = wintypes.BOOL
        k32.SetProcessInformation(proc_handle, process_power_throttling, ctypes.byref(state), ctypes.sizeof(state))


def enable_realtime_audio_process() -> None:
    """
    Ajusta la prioridad del proceso, resolución de temporizador a 1 ms y desactiva
    Windows Efficiency Mode / Power Throttling para mantener audio estable en segundo plano.
    """
    global _PROCESS_TUNED, _TIMER_ACTIVE
    if _PROCESS_TUNED or sys.platform != "win32":
        return
    _PROCESS_TUNED = True

    try:
        winmm = ctypes.WinDLL("winmm")
        if not _TIMER_ACTIVE and winmm.timeBeginPeriod(1) == 0:
            _TIMER_ACTIVE = True
            atexit.register(winmm.timeEndPeriod, 1)
    except Exception:
        pass

    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        proc = k32.GetCurrentProcess()
        _apply_realtime_process_policy(k32, proc)
    except Exception:
        pass


def boost_child_processes(force_reapply: bool = False) -> None:
    """
    Evita que subprocesos hijos (p. ej. QtWebEngineProcess.exe) entren en Windows
    Efficiency Mode (EcoQoS) o bajen de prioridad cuando la app está en segundo plano.
    """
    if sys.platform != "win32":
        return
    try:
        from ctypes import wintypes

        class _ProcessEntry32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        th32cs_snapprocess = 0x00000002
        invalid_handle = wintypes.HANDLE(-1).value
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        snap = k32.CreateToolhelp32Snapshot(th32cs_snapprocess, 0)
        if snap == invalid_handle:
            return

        children_by_parent: dict[int, list[int]] = {}
        live_pids: set[int] = set()
        try:
            entry = _ProcessEntry32W()
            entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
            k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W)]
            k32.Process32FirstW.restype = wintypes.BOOL
            k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W)]
            k32.Process32NextW.restype = wintypes.BOOL

            if k32.Process32FirstW(snap, ctypes.byref(entry)):
                while True:
                    pid = int(entry.th32ProcessID)
                    ppid = int(entry.th32ParentProcessID)
                    live_pids.add(pid)
                    children_by_parent.setdefault(ppid, []).append(pid)
                    if not k32.Process32NextW(snap, ctypes.byref(entry)):
                        break
        finally:
            k32.CloseHandle(snap)

        # Limpiar PIDs muertos del caché
        _PROTECTED_CHILD_PIDS.intersection_update(live_pids)

        # Recorrer árbol de descendientes del proceso actual
        descendants: list[int] = []
        queue = list(children_by_parent.get(os.getpid(), ()))
        seen = set(queue)
        while queue:
            pid = queue.pop(0)
            descendants.append(pid)
            for child_pid in children_by_parent.get(pid, ()):
                if child_pid not in seen:
                    seen.add(child_pid)
                    queue.append(child_pid)

        process_set_info = 0x0200
        process_query_limited = 0x1000
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE

        for pid in descendants:
            if not force_reapply and pid in _PROTECTED_CHILD_PIDS:
                continue
            h_proc = k32.OpenProcess(process_set_info | process_query_limited, False, pid)
            if h_proc:
                try:
                    _apply_realtime_process_policy(k32, h_proc)
                    _PROTECTED_CHILD_PIDS.add(pid)
                finally:
                    k32.CloseHandle(h_proc)
    except Exception:
        pass


def boost_current_thread() -> None:
    """Eleva ligeramente la prioridad del hilo actual y evita su throttling en Windows."""
    if sys.platform != "win32":
        return
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentThread.restype = wintypes.HANDLE
        th = k32.GetCurrentThread()

        thread_priority_above_normal = 1
        k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
        k32.SetThreadPriority.restype = wintypes.BOOL
        k32.SetThreadPriority(th, thread_priority_above_normal)

        state = _PowerThrottlingState(1, 1, 0)
        thread_power_throttling = 4
        if hasattr(k32, "SetThreadInformation"):
            k32.SetThreadInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.SetThreadInformation.restype = wintypes.BOOL
            k32.SetThreadInformation(th, thread_power_throttling, ctypes.byref(state), ctypes.sizeof(state))
    except Exception:
        pass


def lower_current_thread() -> None:
    """Reduce ligeramente la prioridad del hilo para ceder CPU al audio en tiempo real y UI."""
    if sys.platform != "win32":
        return
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentThread.restype = wintypes.HANDLE
        th = k32.GetCurrentThread()

        thread_priority_below_normal = -1
        k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
        k32.SetThreadPriority.restype = wintypes.BOOL
        k32.SetThreadPriority(th, thread_priority_below_normal)
    except Exception:
        pass
