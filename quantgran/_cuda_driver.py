"""Small NVRTC and CUDA driver bindings for the optional Linux decode experiment."""
import ctypes as ct
from functools import lru_cache
from importlib import resources
from importlib.metadata import distribution

import torch

P = ct.c_void_p
# Grid size, output width, number of parameter tensors (apart from the codebook).
SPECS = {"gate_up": (2240, 8960, 4), "down": (1536, 1536, 2),
         "qkv": (512, 2048, 9), "attn_out": (384, 1536, 2)}


def _check(status, op):
    if status:
        raise RuntimeError(f"{op} failed with CUDA status {status}")


def compile_kernel(library=None):
    """Compile directly to sm_75 machine code, without a driver, GPU or nvcc."""
    if library is None:
        library = distribution("nvidia-cuda-nvrtc-cu12").locate_file(
            "nvidia/cuda_nvrtc/lib/libnvrtc.so.12")
    nvrtc = ct.CDLL(str(library))
    source = resources.files("quantgran").joinpath("qwen_nf4.cu").read_bytes()
    program = P()
    _check(nvrtc.nvrtcCreateProgram(ct.byref(program), source, b"qwen_nf4.cu", 0, None, None),
           "nvrtcCreateProgram")
    try:
        flags = (ct.c_char_p * 2)(b"--gpu-architecture=sm_75", b"--std=c++17")
        status = nvrtc.nvrtcCompileProgram(program, len(flags), flags)
        size = ct.c_size_t()
        if status:
            nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(max(size.value, 1))
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"NVRTC compilation failed ({status}) {log.value.decode(errors='replace')}")
        _check(nvrtc.nvrtcGetCUBINSize(program, ct.byref(size)), "nvrtcGetCUBINSize")
        image = ct.create_string_buffer(size.value)
        _check(nvrtc.nvrtcGetCUBIN(program, image), "nvrtcGetCUBIN")
        return image.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ct.byref(program))


@lru_cache(maxsize=None)
def load_kernels(device):
    """Retain the loaded module in the PyTorch device context for the process lifetime."""
    if torch.cuda.get_device_capability(device) != (7, 5):
        raise ValueError("This experimental kernel targets CUDA compute capability 7.5")
    with torch.cuda.device(device):
        driver = ct.CDLL("libcuda.so.1")
        module = P()
        _check(driver.cuModuleLoadData(ct.byref(module), compile_kernel()), "cuModuleLoadData")
        functions = {}
        for name in SPECS:
            fn = P()
            _check(driver.cuModuleGetFunction(ct.byref(fn), module, name.encode()), name)
            functions[name] = fn
        return driver, module, functions


class Launch:
    """Bind immutable weight arguments once. Build input/output arguments per call."""

    def __init__(self, name, table, weights):
        driver, _, functions = load_kernels(table.device)
        self.launch = driver.cuLaunchKernel
        self.fn = functions[name]
        self.grid, self.width, count = SPECS[name]
        if len(weights) != count:
            raise ValueError(f"Wrong number of kernel parameters for {name}")
        self.tensors = (table, *weights)
        self.values = tuple(P(t.data_ptr()) for t in self.tensors)
        self.addresses = tuple(ct.addressof(v) for v in self.values)
        self.args = P * (2 + len(self.addresses))

    def __call__(self, x, stream):
        out = x.new_empty((*x.shape[:-1], self.width))
        a, b = P(x.data_ptr()), P(out.data_ptr())
        args = self.args(ct.addressof(a), ct.addressof(b), *self.addresses)
        _check(self.launch(self.fn, self.grid, 1, 1, 128, 1, 1, 0, P(stream), args, None),
               "cuLaunchKernel")
        return out
