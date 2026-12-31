"""Stands in for PyTorch. It calculates nothing, but has everything that the benchmark uses."""

import os

float32 = float16 = bfloat16 = None


class Tensor:
    T = property(lambda self: self)

    def same(self, *_):
        return self

    fill_ = copy_ = sum = contiguous = __matmul__ = same


def empty(*_, **__):
    return Tensor()


empty_like = randn = randn_like = mm = empty


def init():
    raise RuntimeError("The NVIDIA driver on your system is too old (found version 12060). Please update your GPU driver.")


class cuda:
    init = staticmethod(init)
    is_available = staticmethod(lambda: "FAKE_NO_GPU" not in os.environ)
    device_count = staticmethod(lambda: len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")))
    mem_get_info = staticmethod(lambda i: (1e9 if i == 1 else 80e9, 80e9))
    get_device_capability = staticmethod(lambda _: (9, 0))
    set_device = synchronize = empty_cache = staticmethod(lambda *_: None)
