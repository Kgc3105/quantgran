"""Small, advisory backend choices. Never serialize graphs, code or model weights."""
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

import torch

from ._version import __version__


def fingerprint(model, signature, device, objective, repeats, namespace):
    hardware = [str(device)]
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        hardware += [p.name, p.major, p.minor, p.total_memory, p.multi_processor_count,
                     str(getattr(p, "uuid", "")), torch.backends.cuda.matmul.allow_tf32,
                     torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
                     torch.backends.cudnn.deterministic, torch.backends.cudnn.version()]
    modules = [(name, type(m).__module__, type(m).__qualname__, m.extra_repr())
               for name, m in model.named_modules()]
    tensors = [(n, tuple(t.shape), str(t.dtype), tuple(t.stride()))
               for n, t in (*model.named_parameters(), *model.named_buffers())]
    identity = [1, __version__, platform.python_version(), platform.system(), torch.__version__,
                torch.version.cuda, hardware, torch.get_float32_matmul_precision(),
                torch.are_deterministic_algorithms_enabled(), modules, tensors, namespace,
                signature, objective, repeats]
    return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()


class Decisions:
    def __init__(self, cache):
        self.directory = (Path.home() / ".cache" / "quantgran" / "enhance"
                          if cache is True else Path(cache))

    def get(self, key):
        try:
            with (self.directory / (key + ".json")).open("rb") as f:
                data = json.loads(f.read(513))
            if (type(data) is dict and data.get("key") == key and data.get("schema") == 1
                    and data.get("backend") in ("eager", "cuda_graph")):
                return data["backend"]
        except (ValueError, OSError, RecursionError):
            pass
        return None

    def put(self, key, backend):
        tmp = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as f:
                tmp = Path(f.name)
                json.dump(dict(schema=1, key=key, backend=backend), f)
            os.replace(tmp, self.directory / (key + ".json"))
            return True
        except OSError:
            return False
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
