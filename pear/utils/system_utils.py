import ctypes
import os
import signal

_PR_SET_PDEATHSIG = 1  # prctl option (linux/prctl.h): the signal a child gets when its parent dies
# byte units: GB and MB decimal, as memory and request sizes are reported; MiB where a budget counts binary megabytes
BYTES_PER_GB = 1_000_000_000
BYTES_PER_MB = 1_000_000
BYTES_PER_MIB = 2**20


def die_with_parent() -> None:
    """``preexec_fn`` for child processes: SIGKILL the child when the process that spawned it disappears."""
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


def resident_bytes(pid: int | str = "self") -> int:
    """A process's resident memory now, in bytes, from Linux's /proc; 0 where it cannot be read."""
    try:
        with open(f"/proc/{pid}/statm") as statm:
            return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0
