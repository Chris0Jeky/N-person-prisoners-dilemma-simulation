"""Compile hot loops with Numba when it is installed.

Numba is optional (``pip install "npdl[fast]"``). Without it the same functions
run as plain Python: slower, with the same results for the same seed.
"""

try:
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        """Return the function unchanged."""
        if args and callable(args[0]):
            return args[0]
        return lambda function: function


__all__ = ["HAVE_NUMBA", "njit"]
