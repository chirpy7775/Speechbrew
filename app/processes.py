"""Starts the engine: no console window, lower priority, exits together with the program."""
import os
import signal
import subprocess
from pathlib import Path

import paths

_job = None


def _bind_to_us(proc):
    """Windows: if the program is killed, the engine exits with it."""
    global _job
    import ctypes
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    if _job is None:
        class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            _fields_ = [("t1", ctypes.c_int64), ("t2", ctypes.c_int64), ("flags", w.DWORD),
                        ("min", ctypes.c_size_t), ("max", ctypes.c_size_t), ("active", w.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("sched", w.DWORD),
                        ("io", ctypes.c_uint64 * 6), ("mem", ctypes.c_size_t * 4)]
        _job = k.CreateJobObjectW(None, None)
        limits = Limits(flags=0x2000)  # KILL_ON_JOB_CLOSE
        k.SetInformationJobObject(_job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    k.AssignProcessToJobObject(_job, int(proc._handle))


def spawn(args, **kw):
    kw.setdefault("stdin", subprocess.DEVNULL)
    if paths.WINDOWS:
        # lower priority, so that the computer does not slow down
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    proc = subprocess.Popen([str(a) for a in args], cwd=str(paths.ROOT), **kw)
    if paths.WINDOWS:
        try:
            _bind_to_us(proc)
        except (OSError, AttributeError):
            pass
    return proc


def kill(proc):
    if proc and proc.poll() is None:
        proc.kill()
        proc.wait()


def freeze(proc, on):
    """Freezes the engine in place or lets it go. A frozen one uses no CPU but keeps its memory."""
    if not proc or proc.poll() is not None:
        return
    if paths.WINDOWS:
        import ctypes
        act = ctypes.WinDLL("ntdll")["NtSuspendProcess" if on else "NtResumeProcess"]
        act.argtypes = [ctypes.c_void_p]
        act(int(proc._handle))
    else:
        proc.send_signal(signal.SIGSTOP if on else signal.SIGCONT)


def physical_cores():
    if paths.WINDOWS:
        import ctypes
        query = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
        size = ctypes.c_ulong(0)
        query(0, None, ctypes.byref(size))  # 0 = RelationProcessorCore, one record per core
        buf = ctypes.create_string_buffer(size.value)
        if not query(0, buf, ctypes.byref(size)):
            return 0
        count = pos = 0
        while pos < size.value:
            pos += int.from_bytes(buf.raw[pos + 4:pos + 8], "little")
            count += 1
        return count
    files = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/thread_siblings_list")
    return len({f.read_text() for f in files})


def auto_threads():
    try:
        cores = physical_cores()
    except (OSError, AttributeError):
        cores = 0
    return max(1, min(12, cores or os.cpu_count() or 4))
