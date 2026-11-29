"""Evidence behind the circuit diagram (diagram.py), per architecture and seed.

For the trained model it records three things the diagram's claims rest on:

  skip_accuracy   recall with one whole layer skipped (the block returns its
                  input unchanged). A layer is "not needed" if recall stays
                  at 100% without it.
  attention       for every attention layer, the largest attention weight
                  any head puts from B, B+1 and A₂ onto A₁, B, B+1 and A₂
                  (mean over examples).
  patch           every patching cell with recovery >= 0.1, from
                  patch_<arch>_{A,B}.json, leaving out the residual stream at
                  the corrupted token and at A₂, which restore everything by
                  construction.

Output: results/<seed>/circuit_<arch>.json

    python circuit_check.py --seeds 42 43 44      # needs the final checkpoints
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from data import InductionDataset
from model import HybridLM, HybridConfig

KEY_NAMES = ("A1", "B", "B+1", "A2")


def _key_positions(first_A: int, seq_len: int) -> dict[str, int]:
    return {"A1": first_A, "B": first_A + 1, "B+1": first_A + 2, "A2": seq_len - 1}


def _pos_name(pos: int, keys: dict[str, int]) -> str:
    return next((k for k, p in keys.items() if p == pos), f"pos{pos}")


@torch.no_grad()
def _accuracy(model: HybridLM, ds: InductionDataset, skip: int | None = None) -> float:
    x = model._embed(ds.data)
    for i, layer in enumerate(model.layers):
        if i != skip:
            x, _ = layer(x)
    logits = model.lm_head(model.norm_f(x))[:, -1]
    return float((logits.argmax(-1) == ds.targets).float().mean())


@torch.no_grad()
def circuit_evidence(cfg: HybridConfig, state: dict, patch: dict[str, dict],
                     seq_len: int = 64, vocab_size: int = 64,
                     patch_dist: int | None = None, n: int = 300) -> dict:
    d = patch_dist if patch_dist is not None else seq_len - 16
    ds = InductionDataset(n, seq_len=seq_len, vocab_size=vocab_size,
                          seed=99, min_dist=d, max_dist=d)
    keys = _key_positions(int(ds.first_positions[0]), seq_len)
    model = HybridLM(cfg)
    model.load_state_dict(state)
    model.eval()

    attention = {}
    _, caches = model.run_with_cache(ds.data)
    for li, cache in enumerate(caches):
        if "attn_w" not in cache:
            continue
        w = cache["attn_w"].mean(0)                       # (H, L, L)
        attention[str(li)] = {
            src: {dst: float(w[:, keys[src], keys[dst]].max())
                  for dst in KEY_NAMES if keys[dst] <= keys[src]}
            for src in ("B", "B+1", "A2")
        }

    corrupted = {"A": keys["A1"], "B": keys["B"]}
    cells = {}
    for corr, pg in patch.items():
        out = {}
        for comp, grid in pg["grids"].items():
            for li, row in enumerate(grid):
                for pos, v in enumerate(row):
                    if v is None or v != v or v < 0.1:
                        continue
                    if comp == "resid" and pos in (corrupted[corr], keys["A2"]):
                        continue
                    out[f"L{li}.{comp}@{_pos_name(pos, keys)}"] = round(float(v), 3)
        cells[corr] = out

    return {
        "layer_types": [cfg.layer_type(i) for i in range(cfg.n_layers)],
        "intact_accuracy": _accuracy(model, ds),
        "skip_accuracy": [_accuracy(model, ds, skip=i) for i in range(cfg.n_layers)],
        "attention": attention,
        "patch": cells,
    }


def max_patch(evidence: dict, corruption: str, layer: int, comp: str,
              positions: set[str] | None = None) -> float:
    """Largest recovery of `comp` in `layer` over the given position names
    (all recorded positions if None); 0 if nothing was recorded."""
    best = 0.0
    for key, v in evidence["patch"][corruption].items():
        lc, pos = key.split("@")
        if lc != f"L{layer}.{comp}":
            continue
        if positions is None or pos in positions:
            best = max(best, v)
    return best


if __name__ == "__main__":
    import argparse
    from train import default_hybrid_config

    ARCHS = {"hybrid_ma": "MAMA", "hybrid_am": "AMAM", "mamba": "MMMM", "attn": "AAAA"}
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    rdir = Path(args.results_dir)
    for seed in args.seeds:
        for arch, pat in ARCHS.items():
            ckpt = rdir / "checkpoints" / f"{arch}_s{seed}_final.pt"
            patch_files = {c: rdir / f"s{seed}" / f"patch_{arch}_{c}.json" for c in ("A", "B")}
            if not ckpt.exists() or not all(p.exists() for p in patch_files.values()):
                print(f"{arch} s{seed}: missing checkpoint or patch results — skipped")
                continue
            ev = circuit_evidence(default_hybrid_config(layer_pattern=pat),
                                  torch.load(ckpt, map_location="cpu"),
                                  {c: json.loads(p.read_text()) for c, p in patch_files.items()})
            out = rdir / f"s{seed}" / f"circuit_{arch}.json"
            out.write_text(json.dumps(ev, indent=2))
            print(f"{arch} s{seed}: skip-a-layer accuracy {ev['skip_accuracy']} → {out}")
