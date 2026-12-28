"""Public types for the QuantGran 1.x Python interface.

The reports are ordinary dictionaries at runtime. Additional keys are allowed.
"""
from collections.abc import Callable, Generator
from os import PathLike
from typing import Any, Literal, Protocol, TypedDict

import torch

Checkpoint = str | PathLike[str]
Device = str | torch.device
Budget = int | str
Objective = Literal["throughput", "memory"]
Progress = Callable[[str, int, int], None]


class RuntimePlan(TypedDict):
    model_type: str
    packed: bool
    device: str
    budget_bytes: int
    prompt_tokens: int
    new_tokens: int
    batch_size: int
    capacity: int
    kv_cache_bytes: int
    recurrent_bytes: int
    table_bytes: int
    workspace_bytes: int
    headroom_bytes: int
    minimum_payload_bytes: int
    payload_budget_bytes: int
    payload_bytes: int
    attention_cache_bytes: int
    cpu_cache_bytes: int
    cpu_cache_fits: bool
    cache_fits: bool
    estimated_bytes: int
    without_attention_cache_bytes: int
    fits: bool


class FormatChoice(TypedDict):
    method: str
    bytes: int
    squared_error: float
    relative_mse: float


class _RoutingWeight(TypedDict, total=False):
    routing_weight: float


class ProjectionPlan(FormatChoice, _RoutingWeight):
    name: str
    candidates: list[FormatChoice]


class _ExpertInfo(TypedDict, total=False):
    moe: dict[str, Any]
    routing: dict[str, Any]


class MixedPlan(_ExpertInfo):
    model_type: str
    checkpoint_bytes: int
    retained_bytes: int
    payload_bytes: int
    budget_bytes: int | None
    max_relative_mse: float | None
    group: int
    counts: dict[str, int]
    rows: list[ProjectionPlan]


class QualityReport(TypedDict):
    positions: int
    accuracy_loss: float
    max_accuracy_loss: float | None
    source_accuracy: float
    packed_accuracy: float
    source_perplexity: float
    packed_perplexity: float
    kl: float


class Selection(TypedDict):
    backend: str
    measurements: dict[str, dict[str, Any]]


class _Validation(TypedDict, total=False):
    quality: QualityReport


class OptimizationReport(_Validation):
    runtime: RuntimePlan
    objective: Objective
    reused: bool
    counts: dict[str, int]
    selections: dict[str, Selection]


class Session(Protocol):
    """Available only inside an open inference context."""

    backend: str
    measurements: dict[str, dict[str, Any]]

    def generate(self, prompt: torch.Tensor) -> torch.Tensor: ...
    def stream(self, prompt: torch.Tensor) -> Generator[torch.Tensor, None, None]: ...


class _DeviceInfo(TypedDict, total=False):
    reason: str
    capability: list[int]


class InferenceOptions(_DeviceInfo):
    model_type: str
    device: str
    candidates: list[str]


class _FisherScore(TypedDict, total=False):
    fisher_score: float


class SensitivityRow(_FisherScore):
    name: str
    trial: str
    kl: float
    mse: float
    positions: int


class ThroughputReport(TypedDict):
    batch_size: int
    prompt_tokens: int
    decode_steps: int
    repeats: int
    warmup_runs: int
    last_logits_only: bool
    prefill_ms: float
    decode_tokens_s: float
    per_sequence_tokens_s: float
    ms_per_step: float
    raw_prefill_ms: list[float]
    raw_decode_tokens_s: list[float]


class PerplexityReport(TypedDict):
    positions: int
    window_length: int
    starts: list[int]
    nll_sums: list[float]
    mean_nll: float
    perplexity: float
