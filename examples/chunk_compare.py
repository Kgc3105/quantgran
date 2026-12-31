"""Paired K8/V4 prefill runs with the same CUDA Graph, weights and prompt."""
import sys
from statistics import median
import torch
if __package__:
    from .joint_kv import captured, prefill
    from .prefill_profile import phase
else:
    from joint_kv import captured, prefill
    from prefill_profile import phase
from quantgran.evaluation import _scores


def compare_chunks(model, ids, out, save):
    # Record a clean static-cache control too. The old measurement harness
    # retained prefill K/V tensors in a Mock's call history.
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    out["static_control"] = []
    with captured(model, ids, 255, False) as static:
        for _ in range(2):
            out["static_control"].append(phase(lambda: prefill(static, ids)))
            save()
    del static
    gc.collect()
    torch.cuda.empty_cache()
    # Capture decode once. The prefill implementation does not participate in graph capture.
    with captured(model, ids, 255, True) as state:
        out["kv_bytes"] = state.storage_bytes
        rows = out["variants"] = {}
        forced, baseline = [], None
        for size in (None, 2048, 4096, 4096, 2048, None):
            label = str(size) if size else "full"
            state.prefill_chunk_size = size
            row = rows.setdefault(label, {"samples":[]})
            stat = phase(lambda: prefill(state, ids))
            token = state.token.clone()
            first = int(token.item())
            logits = []
            for i in range(16):
                if baseline is None:
                    forced.append(state.token.clone())
                state.step(forced[i])
                logits.append(state.logits[0].float().cpu().clone())
            actual = torch.stack(logits)
            if baseline is None:
                baseline = actual
            result = _scores(actual, baseline.argmax(-1), baseline)
            stat.update(first_token=first, first_match=first == int(forced[0].item()),
                        kl=result["kl_sum"]/16, agreement=result["correct"]/16)
            stat["decode_32_ms"] = phase(lambda: [state.step() for _ in range(32)])["ms"]
            row["samples"].append(stat)
            row["median_ms"] = median(x["ms"] for x in row["samples"])
            row["max_bytes"] = max(x["peak_bytes"] for x in row["samples"])
            row["passed"] = all(x["first_match"] and x["kl"] <= .005 and x["agreement"] >= .95
                                for x in row["samples"])
            print(label, stat, file=sys.stderr, flush=True)
            save()


if __name__ == "__main__":
    from .prefill_profile import main
    main(compare=True)
