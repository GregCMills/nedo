import gc
from contextlib import contextmanager
from functools import lru_cache
from weakref import WeakSet

import torch
import warp as wp

_recorded = WeakSet()  # whatever holds a recorded graph: solvers' iteration graphs, contact queries


@contextmanager
def recording(owner, graph, **options):
    """torch.cuda.graph(graph, **options), during which no older recorded graph can be freed.

    CUDA refuses that ("operation not permitted when stream is capturing") and the new graph is lost
    with it, or the process. An old solver sits in a reference cycle, so Python's garbage collector
    frees it at any moment, also in the middle of a recording. So the collector waits, and every
    owner of a graph, with all that it refers to, is held until the recording is over.
    """
    held, collecting = list(_recorded), gc.isenabled()
    _recorded.add(owner)
    gc.disable()
    try:
        with torch.cuda.graph(graph, **options):
            yield
    finally:
        if collecting:
            gc.enable()
        del held


@lru_cache(maxsize=None)  # PyTorch hands out 32 streams in turn, and there is the default one
def stream_from_torch(stream):
    """The same Warp stream each time. Warp forgets a stream when the object for it goes, so a second object for
    the same one must never exist: when the first went, a recording with the second failed ("unknown stream")."""
    return wp.stream_from_torch(stream)


@lru_cache(maxsize=16)
def device_from_torch(device):
    return wp.device_from_torch(device)


def warp_stream(device):
    if device.type != "cuda":
        return None
    return stream_from_torch(torch.cuda.current_stream(device))


def from_torch(tensor, *, dtype=None):
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False)


def _param_key(value):
    if isinstance(value, torch.Tensor):
        return (torch.Tensor, value.data_ptr(), value.shape, value.stride(), value.dtype, None)
    if isinstance(value, tuple):
        tensor, dtype = value
        return (torch.Tensor, tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, dtype)
    if isinstance(value, wp.array):
        return (wp.array, value.ptr, value.shape, value.strides)
    if isinstance(value, wp.uint64):
        return (wp.uint64, value.value)
    return value


def _to_warp_arg(value):
    if isinstance(value, torch.Tensor):
        return from_torch(value)
    if isinstance(value, tuple):
        tensor, dtype = value
        return from_torch(tensor, dtype=dtype)
    return value


def _arg_device(value):
    if isinstance(value, torch.Tensor):
        return device_from_torch(value.device)
    if isinstance(value, tuple):
        return device_from_torch(value[0].device)
    return value.device


def pair_threads(cores, points):
    """How many threads share out a loop over contact pairs. A block of 256 for each of the GPU's cores is enough for the few
    pairs of a small mesh, and launching more costs time whether they find work or not."""
    return max(cores * 256, min(cores * 12 * 256, (8 * points + 255) // 256 * 256))


class KernelLauncher:
    """Cache Warp Launch descriptors per (kernel, stream) without pinning temporary GPU tensors.

    Inputs may be Warp arrays/scalars, raw PyTorch tensors, or (tensor, wp_dtype) pairs.
    PyTorch tensors are converted with ``wp.from_torch`` only when their pointer, shape,
    stride, or dtype changes relative to the cached launch descriptor.
    """

    def __init__(self, *, max_blocks=0):
        self.commands = {}
        self.max_blocks = max_blocks

    def launch(self, kernel, count, inputs, *, device=None):
        dev = _arg_device(inputs[0]) if device is None else device
        stream = wp.get_stream(dev)
        key = (kernel, stream)
        cached = self.commands.get(key)
        keys = [_param_key(value) for value in inputs]
        if cached is None:
            wp_inputs = [_to_warp_arg(value) for value in inputs]
            command = wp.launch(kernel, count, inputs=wp_inputs, device=dev, stream=stream,
                                record_cmd=True, max_blocks=self.max_blocks if kernel.grid_stride else 0)
        else:
            command, old_count, old_keys = cached
            if count != old_count:
                command.set_dim(count)
            for index, (value, param_key, old_key) in enumerate(zip(inputs, keys, old_keys)):
                if param_key != old_key:
                    command.set_param_at_index(index, _to_warp_arg(value))
        self.commands[key] = (command, count, keys)
        command.launch()
