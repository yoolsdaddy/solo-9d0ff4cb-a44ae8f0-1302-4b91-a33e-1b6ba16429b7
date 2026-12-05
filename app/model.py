"""Shared-weight checkpoint verification demo.

A tiny two-branch toy language model:

* ``embed`` -- vocabulary embedding, shape (V, D)
* ``head``  -- output layer, shape (D, V)
* ``aux``   -- another embedding-shaped weight with *numerically equal*
               initial values, but it is a fully independent parameter.

The output layer is tied to the embedding (``head == embed.T``), so the
embedding and output-layer gradients must be merged into a single update of
the shared tensor.  ``aux`` participates in the forward pass but is updated
only by its own gradient -- it is the control that shows "same values" does
not mean "shared".

Forward pass for a bag-of-words input ``x``::

    h = x @ embed + x @ aux
    logits = h @ head          # head == embed.T

Both branches use the exact same six samples and the exact same random
seed, so any difference between "load checkpoint then train" and "keep
training" comes from the checkpoint round-trip, not from data.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

VOCAB = ["a", "b", "c", "d", "e"]
V = len(VOCAB)
D = 4
N_SAMPLES = 6
LR = 0.5
STEPS = 2

_SEED = np.array(
    [
        [1.0, 2.0, 3.0, 4.0],
        [0.5, -1.0, 1.5, -2.0],
        [2.0, 0.0, -2.0, 1.0],
        [-0.5, 0.5, 1.0, 2.5],
        [1.5, -1.5, 0.25, -0.25],
    ],
    dtype=np.float64,
)

FORMAT_FULL = "full_npz"
FORMAT_TIED = "tied_npz"
ARRAY_NAMES = ("embed", "head", "bias")


@dataclass
class Params:
    embed: np.ndarray
    head: np.ndarray
    bias: np.ndarray

    def copy(self) -> "Params":
        return Params(self.embed.copy(), self.head.copy(), self.bias.copy())


def initial_params() -> Params:
    embed = _SEED.copy()
    head = embed.T.copy()
    bias = embed.copy()
    return Params(embed, head, bias)


def get_samples() -> list[dict[str, Any]]:
    """Six fixed samples in token space plus one-hot inputs.

    The target for sample ``i`` is class ``(i + 1) % V``.  Every branch of
    the demo uses this same list and nothing is generated mid-request.
    """
    rng = np.random.default_rng(1234)
    samples = []
    for i in range(N_SAMPLES):
        # Alternate between 2 and 3 distinct tokens so the samples are not
        # all structurally identical, while staying fully deterministic.
        n_tokens = 2 if i % 2 == 0 else 3
        ids = sorted(rng.choice(V, size=n_tokens, replace=False).tolist())
        x = np.zeros(V, dtype=np.float64)
        x[ids] = 1.0
        samples.append(
            {
                "id": i,
                "tokens": [VOCAB[j] for j in ids],
                "target": VOCAB[(i + 1) % V],
                "x": x,
            }
        )
    return samples


SAMPLES = get_samples()


def _forward(params: Params, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits, combined hidden representation)."""
    hidden = x @ params.embed + x @ params.bias
    logits = hidden @ params.head
    return logits, hidden


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _sample_loss_and_grads(
    params: Params, sample: dict[str, Any], batch_size: int
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Cross-entropy gradient for one sample, averaged over the batch."""
    logits, hidden = _forward(params, sample["x"])
    probs = _softmax(logits)
    target = (sample["id"] + 1) % V
    # Numerically stable log-softmax, averaged over the batch so the reported
    # loss and the returned gradients share the same scale.
    log_probs = logits - logits.max() - np.log(np.exp(logits - logits.max()).sum())
    loss = float(-log_probs[target]) / batch_size

    dlogits = probs.copy()
    dlogits[target] -= 1.0
    dlogits /= batch_size

    # logits = hidden @ head  ->  dhead = hidden^T @ dlogits
    dhead = np.outer(hidden, dlogits)
    dhidden = dlogits @ params.head.T
    # h = x @ embed + x @ aux, so both embedding-shaped weights receive
    # the same direct gradient (driven by the same one-hot input).
    dembed = np.outer(sample["x"], dhidden)
    dbias = dembed.copy()
    return loss, dembed, dhead, dbias


def _gradients_from_aggregates(
    params: Params,
    x: np.ndarray,
    row_counts: np.ndarray,
    target_counts: np.ndarray,
    sample_count: int,
) -> tuple[dict[str, np.ndarray], float]:
    """Full-batch gradient from one forward pass per *distinct* bag.

    ``x`` has shape (B, V): row ``b`` is a bag's raw word-frequency vector.
    ``row_counts[b]`` is how many CSV/sample rows share that bag and
    ``target_counts[b, t]`` how many of them target class ``t``.  All rows in
    a bag produce identical logits, so summing their per-row gradients is
    exactly ``(row_counts * probs - target_counts) / N``; no row is dropped
    from the mean.  B is bounded by the caller's in-memory bag cap.
    """
    x = np.asarray(x, dtype=np.float64)
    row_counts = np.asarray(row_counts, dtype=np.float64)
    target_counts = np.asarray(target_counts, dtype=np.float64)

    hidden = x @ params.embed + x @ params.bias
    logits = hidden @ params.head
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    denom = exp.sum(axis=1, keepdims=True)
    probs = exp / denom
    log_probs = shifted - np.log(denom)
    loss = float(-(target_counts * log_probs).sum()) / sample_count

    # Sum of the per-row dlogits over every row of this bag.
    dlogits = (row_counts[:, None] * probs - target_counts) / sample_count
    dhead = hidden.T @ dlogits
    dhidden = dlogits @ params.head.T
    dembed = x.T @ dhidden
    return {
        "embed": dembed,
        "head": dhead,
        "bias": dembed.copy(),
    }, loss


def _bags_from_samples(
    samples: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse samples with identical count vectors into bag aggregates.

    Rows in the same bag share the forward pass; their target counts differ,
    so every row still contributes to the full-batch mean gradient.
    """
    bags: dict[tuple[float, ...], dict[str, Any]] = {}
    for s in samples:
        x = np.asarray(s["x"], dtype=np.float64)
        key = tuple(x.tolist())
        bag = bags.get(key)
        if bag is None:
            bag = {
                "x": x,
                "rows": 0.0,
                "targets": np.zeros(V, dtype=np.float64),
            }
            bags[key] = bag
        bag["rows"] += 1.0
        target = s.get("target")
        if isinstance(target, str) and target in VOCAB:
            target_id = VOCAB.index(target)
        else:
            target_id = (int(s["id"]) + 1) % V
        bag["targets"][target_id] += 1.0

    ordered = list(bags.values())
    x = np.stack([b["x"] for b in ordered])
    rows = np.asarray([b["rows"] for b in ordered], dtype=np.float64)
    target_counts = np.stack([b["targets"] for b in ordered])
    return x, rows, target_counts


def batch_gradient_stats(
    params: Params, samples: list[dict[str, Any]] | None = None
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Gradients for a batch plus how many forwards the optimized path used.

    Identical bags are forwarded once even when they carry different targets.
    """
    samples = samples or SAMPLES
    x, rows, target_counts = _bags_from_samples(samples)
    grads, loss = _gradients_from_aggregates(
        params, x, rows, target_counts, len(samples)
    )
    stats = {
        "sample_count": len(samples),
        "bag_count": len(x),
        "forward_count": len(x),
        "peak_bags": len(x),
        "loss": loss,
    }
    return grads, stats


BAG_STATS = {
    "sample_count": len(SAMPLES),
    "bag_count": len(_bags_from_samples(SAMPLES)[0]),
    "forward_count": len(_bags_from_samples(SAMPLES)[0]),
    "peak_bags": len(_bags_from_samples(SAMPLES)[0]),
}


def batch_gradients(
    params: Params, samples: list[dict[str, Any]] | None = None
) -> dict[str, np.ndarray]:
    grads, _stats = batch_gradient_stats(params, samples)
    return grads


def merged_embed_gradient(grads: dict[str, np.ndarray]) -> np.ndarray:
    """The gradient applied to the single shared tensor.

    ``head`` is stored as ``embed.T``.  If we updated ``embed`` and ``head``
    separately we would effectively update the same numbers twice (and in
    contradictory directions).  The tied update therefore sums the
    output-layer gradient -- transposed back into embedding orientation --
    with the embedding gradient, then assigns ``embed`` once and derives
    ``head = embed.T``.  The independent weight is *not* part of this merge.
    """
    return grads["embed"] + grads["head"].T


def train_step(
    params: Params, samples: list[dict[str, Any]] | None = None, lr: float = LR
) -> Params:
    """One SGD step: one update of the shared tensor, one of the independent one."""
    samples = samples or SAMPLES
    grads = batch_gradients(params, samples)
    return sgd_train_step_from_grads(params, grads, lr)


def sgd_train_step_from_grads(
    params: Params, grads: dict[str, np.ndarray], lr: float = LR
) -> Params:
    """Apply one SGD update given already-accumulated full-batch gradients."""
    new_embed = params.embed - lr * merged_embed_gradient(grads)
    # The tie is re-established by assignment; head is never updated again.
    new_head = new_embed.T.copy()
    # Independent weight follows its own gradient, without the merged term.
    new_bias = params.bias - lr * grads["bias"]
    return Params(new_embed, new_head, new_bias)


def train_steps(
    params: Params, steps: int = STEPS, samples: list[dict[str, Any]] | None = None
) -> Params:
    out = params.copy()
    for _ in range(steps):
        out = train_step(out, samples)
    return out


# ---------------------------------------------------------------------------
# Checkpoint formats
# ---------------------------------------------------------------------------


def export_full_npz(params: Params) -> bytes:
    """Legacy-compatible NPZ: one array per parameter, readable by old scripts."""
    buf = io.BytesIO()
    np.savez(buf, embed=params.embed, head=params.head, bias=params.bias)
    return buf.getvalue()


def export_tied_npz(params: Params) -> bytes:
    """Compact NPZ: one copy of the shared weight + explicit binding metadata.

    Compression is used because the point of the tied format is to avoid
    storing the duplicate array; at this toy size the ZIP/metadata overhead
    is visible, and an uncompressed tied file can even exceed the full one.
    """
    buf = io.BytesIO()
    binding = {
        "tied_weights": {
            "embed": {"transform": "identity"},
            "head": {"transform": "transpose"},
        },
        "independent": ["bias"],
    }
    np.savez_compressed(
        buf,
        tied_weights=params.embed,
        __binding__=np.array(json.dumps(binding, sort_keys=True)),
        bias=params.bias,
    )
    return buf.getvalue()


def npz_sizes(raw: bytes) -> dict[str, int]:
    """Uncompressed byte size of each array in an NPZ (matching ``.npy`` payload)."""
    sizes: dict[str, int] = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for info in zf.infolist():
            if info.filename.endswith(".npy"):
                sizes[info.filename[:-4]] = info.file_size
    return sizes


def checkpoint_info(params: Params) -> dict[str, Any]:
    full = export_full_npz(params)
    tied = export_tied_npz(params)
    return {
        "full": {
            "format": FORMAT_FULL,
            "bytes": len(full),
            "arrays": npz_sizes(full),
        },
        "tied": {
            "format": FORMAT_TIED,
            "bytes": len(tied),
            "arrays": npz_sizes(tied),
        },
        "saved_bytes": len(full) - len(tied),
        "shared_array_bytes": int(params.embed.nbytes),
    }


def _binding_from(names: Iterable[str], data: Any) -> dict[str, Any] | None:
    names = set(names)
    if "__binding__" not in names:
        return None
    raw = data["__binding__"]
    text = raw.item() if hasattr(raw, "item") else str(raw)
    binding = json.loads(str(text))
    tied = binding.get("tied_weights")
    if not isinstance(tied, dict) or "embed" not in tied or "head" not in tied:
        raise ValueError("绑定关系缺少 embed/head 条目")
    return binding


def load_npz(raw: bytes, current: Params) -> tuple[Params | None, dict[str, Any]]:
    """Load a checkpoint, refusing contradictory shared-weight arrays.

    Returns ``(params, report)``.  When ``params`` is ``None`` the checkpoint
    was rejected and the caller must keep ``current`` untouched.
    """
    report: dict[str, Any] = {"loaded": False, "reason": None, "format": None}

    def reject(reason: str) -> tuple[None, dict[str, Any]]:
        report["reason"] = reason
        return None, report

    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            names = list(data.files)
            report["arrays"] = names
            report["bytes"] = len(raw)
            report["sizes"] = npz_sizes(raw)
            binding = _binding_from(names, data)

            if binding is not None:
                report["format"] = FORMAT_TIED
                report["binding"] = binding
                if "tied_weights" not in names:
                    return reject("绑定格式缺少唯一共享权重数组 tied_weights")
                shared = data["tied_weights"].copy()
                if shared.shape != (V, D):
                    return reject(
                        f"共享权重形状不符：期望 {(V, D)}，读取 {shared.shape}"
                    )
                embed = shared
                head = embed.T.copy()
                bias = (
                    data["bias"].copy()
                    if "bias" in names
                    else current.bias.copy()
                )
                if bias.shape != (V, D):
                    return reject(
                        f"独立权重形状不符：期望 {(V, D)}，读取 {bias.shape}"
                    )
                # The single stored tensor is authoritative; both views are
                # derived from it, so they cannot disagree.
                report["loaded"] = True
                return Params(embed, head, bias), report

            # Legacy/full path: every array present and the two tied arrays
            # must agree as exact transposes.
            report["format"] = FORMAT_FULL
            missing = [n for n in ARRAY_NAMES if n not in names]
            if missing:
                return reject(f"缺少必需的数组：{missing}")
            embed = data["embed"].copy()
            head = data["head"].copy()
            if embed.shape != (V, D) or head.shape != (D, V):
                return reject(
                    f"数组形状与模型不符：embed {embed.shape}，head {head.shape}；"
                    f"期望 {(V, D)} 与 {(D, V)}"
                )
            if not np.allclose(embed.T, head, rtol=1e-7, atol=1e-7):
                diff = float(np.max(np.abs(embed.T - head)))
                report["mismatch_max_abs"] = diff
                return reject(
                    "共享权重的两份数组互相矛盾：head 与 embed 的转置不相等"
                    f"（最大绝对差 {diff:.6g}）。已保留当前模型，未应用检查点。"
                )
            bias = data["bias"].copy()
            if bias.shape != (V, D):
                return reject(
                    f"独立权重形状不符：期望 {(V, D)}，读取 {bias.shape}"
                )
            # Re-derive head from embed so the in-memory model stays tied.
            report["loaded"] = True
            return Params(embed, embed.T.copy(), bias), report
    except (ValueError, KeyError, zipfile.BadZipFile, OSError, json.JSONDecodeError) as exc:
        return reject(f"无法解析 NPZ：{exc}")


def max_abs_diff(a: Params, b: Params) -> dict[str, float]:
    return {
        "embed": float(np.max(np.abs(a.embed - b.embed))),
        "head": float(np.max(np.abs(a.head - b.head))),
        "bias": float(np.max(np.abs(a.bias - b.bias))),
    }


def max_diff_value(diff: dict[str, float]) -> float:
    return max(diff.values()) if diff else 0.0
