"""Small NVRTC and CUDA driver bindings for the optional NVIDIA decode experiment."""
import ctypes as ct
from contextlib import nullcontext
import os
from functools import lru_cache
from importlib import resources
from importlib.metadata import distribution, PackageNotFoundError
from pathlib import Path
import sys

import torch

P = ct.c_void_p
# Grid size, output width, number of parameter tensors (apart from the codebook).
SPECS = {"gate_up": (2240, 8960, 4), "down": (1536, 1536, 2),
         "qkv": (512, 2048, 9), "attn_out": (384, 1536, 2),
         "gate_up35": (2304, 9216, 4), "down35": (2560, 2560, 2),
         "qkv35": (2560, 10240, 6), "delta35": (3088, 12352, 8),
         "out35": (640, 2560, 2)}


def _check(status, op):
    if status:
        raise RuntimeError(f"{op} failed with CUDA status {status}")


def _nvrtc_library():
    win = sys.platform == "win32"
    folders = [Path(torch.__file__).parent / "lib"]
    for package in ("nvidia-cuda-nvrtc-cu12", "nvidia-cuda-nvrtc"):
        try:
            root = distribution(package).locate_file("nvidia")
        except PackageNotFoundError:
            continue
        for name in ("cuda_nvrtc", "cu13"):
            folders.append(root / name / ("bin" if win else "lib"))
    for folder in folders:
        for path in sorted(folder.glob("nvrtc64_*.dll" if win else "libnvrtc.so.*"), reverse=True):
            if ".alt." not in path.name:
                return path
    raise RuntimeError("NVRTC not found. Install the CUDA runtime compiler matching your PyTorch build.")


def _target(nvrtc, capability):
    major, minor = capability
    target = 10 * major + minor
    count = ct.c_int()
    _check(nvrtc.nvrtcGetNumSupportedArchs(ct.byref(count)), "nvrtcGetNumSupportedArchs")
    supported = (ct.c_int * count.value)()
    _check(nvrtc.nvrtcGetSupportedArchs(supported), "nvrtcGetSupportedArchs")
    if target < 75 or target not in supported:
        raise ValueError(f"Requires sm_75 or newer and NVRTC supporting sm_{target}. Use stock NF4.")
    return f"--gpu-architecture=sm_{target}".encode()


def compile_kernel(library=None, *, capability=(7, 5)):
    """Compile native machine code for one architecture without nvcc."""
    if library is None:
        library = _nvrtc_library()
    folder = Path(library).resolve().parent
    with os.add_dll_directory(str(folder)) if sys.platform == "win32" else nullcontext():
        return _compile(library, capability)


def _compile(library, capability):
    nvrtc = ct.CDLL(str(library))
    target = _target(nvrtc, capability)
    source = resources.files("quantgran").joinpath("qwen_nf4.cu").read_bytes()
    program = P()
    _check(nvrtc.nvrtcCreateProgram(ct.byref(program), source, b"qwen_nf4.cu", 0, None, None),
           "nvrtcCreateProgram")
    try:
        flags = (ct.c_char_p * 2)(target, b"--std=c++17")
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
    capability = torch.cuda.get_device_capability(device)
    with torch.cuda.device(device):
        driver = ct.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        module = P()
        image = compile_kernel(capability=capability)
        _check(driver.cuModuleLoadData(ct.byref(module), image), "cuModuleLoadData")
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
