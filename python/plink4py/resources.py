"""Threads and memory of a call."""

from . import _core


def plink4r_resources(threads=0, mem_gb=0.0):
    """The threads and the memory budget (GB) that a call with these arguments uses.

    A positive value is kept; 0 is detected: the allocation of the scheduler (SLURM, PBS, LSF, SGE) or the CPU affinity,
    else 4 threads; half of the smallest memory limit found, at most 16 GB on a machine without one. Nothing is written.
    """
    if threads != int(threads) or threads < 0:
        raise ValueError("threads must be 0 (detect) or a positive integer.")
    if not 0 <= mem_gb < float("inf"):
        raise ValueError("mem_gb must be 0 (detect) or a positive number.")
    return _core.resources(int(threads), float(mem_gb))


def n_threads(threads):
    return plink4r_resources(threads, 1)["threads"]
