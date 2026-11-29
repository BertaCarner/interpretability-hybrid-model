"""Q2 — Each piece of the induction circuit, measured on its own over training.

Patching measures how much a component changes the final answer. In a
circuit whose pieces work in series, no piece changes the answer until all
of them exist, so in formation.py every patching curve rises at the same
step by construction. To ask which piece forms first, each piece has to be
measured without going through the others.

The induction head is the attention head that, at the final A₂, looks back
to the token after A₁ (or the one after that). It is located once, in the
trained model, and followed back through the formation checkpoints:

  previous token  Can A₁ be read off the position the head looks up, at
                  the input of the head's layer? (Linear probe, held-out
                  accuracy; chance 1/64.) This is what lets the head
                  recognise the place "after A".
  matching        How much of the head's attention at A₂ goes to that
                  position. (Uniform attention over 64 positions ≈ 0.016.)
  copying         If the head is made to attend only to that position, how
                  often is the answer B? This tests whether what the head
                  reads there is turned into the answer, whatever it
                  attends to on its own.
  behaviour       Plain accuracy at A₂.

All four are fractions in [0, 1], so they can share an axis.

Architectures without an attention layer (MMMM) have no head to follow and
are skipped.

Output: results/<seed>/pieces_<arch>.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

import torch

from data import InductionDataset
from model import HybridLM, HybridConfig

PROBE_EXAMPLES = 3000      # ~47 per class at vocab 64
PROBE_TRAIN_FRAC = 0.8
PROBE_RIDGE = 10.0         # on standardised features
EVAL_EXAMPLES = 400
LOOKUP_OFFSETS = (1, 2)    # the head may look up B (A₁+1) or the token after it


def _fixed_distance_set(n: int, seq_len: int, vocab_size: int, dist: int,
                        seed: int) -> InductionDataset:
    return InductionDataset(n, seq_len=seq_len, vocab_size=vocab_size,
                            seed=seed, min_dist=dist, max_dist=dist)


@torch.no_grad()
def locate_induction_head(model: HybridLM, ds: InductionDataset,
                          device: str = "cpu") -> dict | None:
    """The (layer, head, lookup position) whose attention from A₂ to B or
    B+1 is largest on average, or None if the model has no attention."""
    model.to(device).eval()
    first_A = int(ds.first_positions[0])
    # 200 examples locate the head reliably and keep the cached Mamba states small
    _, caches = model.run_with_cache(ds.data[:200].to(device))
    best = None
    for li, cache in enumerate(caches):
        if "attn_w" not in cache:
            continue
        w = cache["attn_w"][:, :, -1, :].mean(0)          # (H, L) from A₂
        for off in LOOKUP_OFFSETS:
            head = int(w[:, first_A + off].argmax())
            weight = float(w[head, first_A + off])
            if best is None or weight > best["weight"]:
                best = {"layer": li, "head": head, "lookup": first_A + off,
                        "lookup_name": "B" if off == 1 else "B+1",
                        "weight": weight}
    return best


def _probe_accuracy(feats: torch.Tensor, labels: torch.Tensor,
                    n_classes: int) -> float:
    """Held-out accuracy of a ridge-regression probe onto one-hot labels."""
    X = feats.double().cpu()
    y = labels.cpu()
    n_train = int(len(X) * PROBE_TRAIN_FRAC)
    mu, sd = X[:n_train].mean(0), X[:n_train].std(0) + 1e-6
    X = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, dtype=X.dtype)], dim=1)
    Y = torch.nn.functional.one_hot(y[:n_train], n_classes).double()
    Xtr = X[:n_train]
    W = torch.linalg.solve(Xtr.T @ Xtr + PROBE_RIDGE * torch.eye(X.shape[1], dtype=X.dtype),
                           Xtr.T @ Y)
    pred = (X[n_train:] @ W).argmax(1)
    return float((pred == y[n_train:]).double().mean())


@torch.no_grad()
def _chunk_pieces(model: HybridLM, head: dict, seqs: torch.Tensor,
                  targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-example (matching weight, correct, correct with forced attention)."""
    L_ind, h, lookup = head["layer"], head["head"], head["lookup"]
    x = model._embed(seqs)
    for layer in model.layers[:L_ind]:
        x, _ = layer(x)
    x_in = x
    ind = model.layers[L_ind]
    x, cache = ind(x_in)
    matching = cache["attn_w"][:, h, -1, lookup]

    def _correct(x: torch.Tensor) -> torch.Tensor:
        for layer in model.layers[L_ind + 1:]:
            x, _ = layer(x)
        logits = model.lm_head(model.norm_f(x))[:, -1, :]
        return (logits.argmax(-1) == targets).float()

    correct = _correct(x)

    # Copying: the head's output at A₂ as if it attended only to `lookup`;
    # the other heads keep their own attention.
    B, L, D = x_in.shape
    V = cache["V"]                                         # (B, L, H, d_h)
    vals = cache["attn_w"] @ V.permute(0, 2, 1, 3)         # (B, H, L, d_h)
    vals[:, h, -1] = V[:, lookup, h]
    forced = ind.out_proj(vals.permute(0, 2, 1, 3).reshape(B, L, D))
    mask = torch.zeros(L, dtype=torch.bool, device=seqs.device)
    mask[-1] = True
    x, _ = ind(x_in, attn_out_override=forced, attn_out_mask=mask)
    return matching, correct, _correct(x)


@torch.no_grad()
def measure_pieces(model: HybridLM, head: dict, probe_ds: InductionDataset,
                   eval_ds: InductionDataset, device: str = "cpu",
                   chunk: int = 100) -> dict:
    """The four measures for one checkpoint (see module docstring).
    Examples go through in chunks: a Mamba layer keeps its state at every
    position, (batch, length, 256, 16) floats, which is large for thousands
    of sequences."""
    model.to(device).eval()
    L_ind, lookup = head["layer"], head["lookup"]
    first_A = int(probe_ds.first_positions[0])

    # Previous token: the sequence after `lookup` cannot affect it (causal),
    # so only the first lookup+1 tokens are run.
    feats = []
    for i in range(0, len(probe_ds), chunk):
        x = model._embed(probe_ds.data[i:i + chunk, :lookup + 1].to(device))
        for layer in model.layers[:L_ind]:
            x, _ = layer(x)
        feats.append(x[:, lookup])
    prev_token = _probe_accuracy(torch.cat(feats), probe_ds.data[:, first_A],
                                 model.config.vocab_size)

    parts = [_chunk_pieces(model, head, eval_ds.data[i:i + chunk].to(device),
                           eval_ds.targets[i:i + chunk].to(device))
             for i in range(0, len(eval_ds), chunk)]
    matching, correct, forced = (torch.cat(t) for t in zip(*parts))
    return {"behaviour": float(correct.mean()), "prev_token": prev_token,
            "matching": float(matching.mean()), "copying": float(forced.mean())}


def thin_steps(steps: list[int], dense_window: list[int] | None,
               every_after: int = 2500) -> list[int]:
    """Every checkpoint up to the end of the dense window around the jump,
    then one every `every_after` steps (after the jump little changes, and
    each checkpoint costs several seconds on a CPU)."""
    end = dense_window[1] if dense_window else 0
    return [s for s in steps if s <= end or s % every_after == 0]


def run_circuit_pieces(
    cfg: HybridConfig,
    final_state: dict,
    checkpoints: Iterable[tuple[int, Callable[[], dict]]],
    run_name: str,
    seq_len: int = 64,
    vocab_size: int = 64,
    patch_dist: int | None = None,      # None → seq_len - 16
    device: str = "cpu",
    out_path: str | Path | None = None,
) -> dict | None:
    """Locate the induction head in the trained model, then measure each
    piece at every checkpoint. `checkpoints` yields (step, load_state)."""
    d = patch_dist if patch_dist is not None else seq_len - 16
    probe_ds = _fixed_distance_set(PROBE_EXAMPLES, seq_len, vocab_size, d, seed=123)
    eval_ds = _fixed_distance_set(EVAL_EXAMPLES, seq_len, vocab_size, d, seed=99)

    model = HybridLM(cfg)
    model.load_state_dict(final_state)
    head = locate_induction_head(model, eval_ds, device)
    if head is None:
        print(f"  {run_name}: no attention layer — skipped")
        return None
    print(f"  {run_name}: induction head L{head['layer']} head {head['head']}, "
          f"looks up {head['lookup_name']} (weight {head['weight']:.2f})")

    records = []
    for step, load_state in checkpoints:
        model = HybridLM(cfg)
        model.load_state_dict(load_state())
        rec = {"step": step, **measure_pieces(model, head, probe_ds, eval_ds, device)}
        records.append(rec)
        print(f"  step {step:6d} | acc {rec['behaviour']:.2f} | prev-token "
              f"{rec['prev_token']:.2f} | matching {rec['matching']:.2f} | "
              f"copying {rec['copying']:.2f}", flush=True)

    result = {
        "run_name": run_name,
        "layer_types": [cfg.layer_type(i) for i in range(cfg.n_layers)],
        "head": head,
        "patch_dist": d,
        "chance": {"prev_token": 1 / vocab_size, "matching": 1 / seq_len,
                   "copying": 1 / vocab_size, "behaviour": 1 / vocab_size},
        "records": records,
    }
    if out_path is not None:
        Path(out_path).write_text(json.dumps(result, indent=2))
        print(f"Saved circuit pieces to {out_path}")
    return result
