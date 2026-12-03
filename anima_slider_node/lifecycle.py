"""Rollback helpers for temporary mutations of a shared training model."""

import logging
from contextlib import contextmanager
from functools import partial

LOGGER = logging.getLogger(__name__)
_MISSING = object()


def _restore_attr(obj, name, old):
    if old is _MISSING:
        if name in vars(obj):
            delattr(obj, name)
    else:
        setattr(obj, name, old)


class Rollback:
    def __init__(self, error_code):
        self.actions = []
        self.error_code = error_code
        self.succeeded = False

    def add(self, fn, *args):
        self.actions.append(partial(fn, *args))

    def set_attr(self, obj, name, value):
        # Preserve an instance attribute vs an inherited class method.
        self.add(_restore_attr, obj, name, vars(obj).get(name, _MISSING))
        setattr(obj, name, value)

    def commit(self):
        self.actions.clear()

    def run(self, primary=None):
        first = None
        for undo in reversed(self.actions):
            try:
                undo()
            except BaseException as exc:
                if first is None:
                    first = exc
                LOGGER.exception("%s: restoration action failed", self.error_code)
        self.actions.clear()
        self.succeeded = first is None
        if first is not None and primary is None:
            if not isinstance(first, Exception):
                raise first
            raise RuntimeError(f"{self.error_code}: {first}") from first


@contextmanager
def temporary_changes(error_code):
    rollback = Rollback(error_code)
    try:
        yield rollback
    except BaseException as exc:
        rollback.run(primary=exc)
        raise
    else:
        rollback.run()
