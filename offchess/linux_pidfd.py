"""Linux PID handles for the ML supervisor; never degrade to signaling a bare PID.

The production Conda Python was built against headers older than the host's
Linux 5.15 kernel. Prefer the stdlib; otherwise use the native x86-64 ABI.
"""
import ctypes
import os
import platform
import signal
import sys


def _linux(number, *args):
    if sys.platform != 'linux' or platform.machine() != 'x86_64':
        raise OSError('A native pidfd implementation is required on this platform')
    libc = ctypes.CDLL(None, use_errno=True); libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *args)
    if result == -1:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return result


def pidfd_open(pid, flags=0):
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid, flags)
    return _linux(434, ctypes.c_int(pid), ctypes.c_uint(flags))


def pidfd_send_signal(fd, sig, siginfo=None, flags=0):
    if siginfo is not None or flags != 0:
        raise ValueError('only ordinary, process-scoped signaling is supported')
    if hasattr(signal, 'pidfd_send_signal'):
        return signal.pidfd_send_signal(fd, sig, None, 0)
    _linux(424, ctypes.c_int(fd), ctypes.c_int(sig), ctypes.c_void_p(), ctypes.c_uint(0))
