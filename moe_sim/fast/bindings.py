"""Inject local dependencies into frozen reference functions without global patches."""

from functools import update_wrapper
from types import FunctionType


def bind(fn, **dependencies):
    # Keep the archived validation code byte-for-byte intact. An isolated
    # namespace lets reference and native solves run concurrently.
    if dependencies.keys() - fn.__globals__.keys():
        raise RuntimeError(f"reference dependencies changed in {fn.__qualname__}")
    namespace = fn.__globals__ | dependencies
    copy = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    copy.__kwdefaults__ = fn.__kwdefaults__
    namespace[fn.__name__] = copy  # Recursive sensitivity runs.
    return update_wrapper(copy, fn)
