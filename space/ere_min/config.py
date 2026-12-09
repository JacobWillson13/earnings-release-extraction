"""Minimal stub so vendored `split.py` imports cleanly without pipeline deps."""


def load_settings(*args, **kwargs):
    raise RuntimeError("Pipeline settings are not used inside the Space app.")
