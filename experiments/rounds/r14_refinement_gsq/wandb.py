"""No-op WandB shim for the Round-14 GSQ run, whose config disables logging."""

run = None


def init(*_args, **_kwargs):
    return None


def log(*_args, **_kwargs):
    return None


def finish(*_args, **_kwargs):
    return None


class _Config:
    def update(self, *_args, **_kwargs):
        return None


config = _Config()
