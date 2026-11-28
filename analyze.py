"""Mechanistic analysis tools for the trained HybridLM.

Four modules:
1. Memory timescales       — how far back each Mamba layer remembers, after
                             training vs at initialisation
2. Decoding B from h_t     — is B's identity in the SSM state, read the way
                             the trigger step reads it?
3. State-dim ablation      — silence the state dims that matter most on their
                             own, vs random dims
4. Pathway ablation        — switch off the SSM memory and / or the conv in
                             each Mamba layer: which of the two ways a Mamba
                             block can move information between positions does
                             the model actually rely on?
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import HybridLM, HybridConfig, SimpleMambaBlock, mamba_ablation


@torch.no_grad()
def eval_induction(
    model: HybridLM,
    dataset,                     # InductionDataset
    n_examples: int = 200,
    device: str = "cpu",
    batch_size: int = 64,
    offset: int = 0,             # first example used
) -> tuple[float, float]:
    """(accuracy, mean logit(B) - logit(B')) at the trigger position, on
    examples offset .. offset + n_examples of `dataset`."""
    model.eval()
    stop = min(offset + n_examples, len(dataset))
    n = max(stop - offset, 0)
    correct = 0
    ld_sum = 0.0
    for start in range(offset, stop, batch_size):
        end = min(start + batch_size, stop)
        seqs = dataset.data[start:end].to(device)
        targets = dataset.targets[start:end].to(device)
        foils = dataset.foils[start:end].to(device)
        logits = model(seqs)[:, -1, :]                       # (B, V)
        correct += (logits.argmax(-1) == targets).sum().item()
        c = logits.gather(1, targets.view(-1, 1)).squeeze(1)
        f = logits.gather(1, foils.view(-1, 1)).squeeze(1)
        ld_sum += (c - f).sum().item()
    return correct / max(n, 1), ld_sum / max(n, 1)


# ---------------------------------------------------------------------------
# 1. Memory timescales
# ---------------------------------------------------------------------------

@dataclass
class EigenResult:
    layer: int                       # index in HybridLM.layers (Mamba layers only)
    eigenvalue_magnitudes: list[float]  # |λ| sorted descending; diagonal SSM → real
    decay_timescales: list[float]    # τ = -1/log|λ| in steps, trained A and Δ,
                                     # longest memory first
    init_timescales: list[float]     # same for the model at initialisation:
                                     # its own A and its own Δ
    mean_delta: float                # mean Δ on real data, trained model
    A_mean: list[float]              # mean A over d_inner per state dim
    A_std: list[float]
    init_mean_delta: Optional[float] = None   # mean Δ at initialisation


@torch.no_grad()
def empirical_mean_delta(model: HybridLM, dataset, n_examples: int = 64,
                         device: str = "cpu") -> dict[int, float]:
    """Mean Δ per Mamba layer measured on real data.

    Δ is input-dependent (selective) — using an arbitrary fixed Δ (e.g. 0.1)
    can distort the implied timescales τ = -1/log|exp(Δ·A)| by an order of
    magnitude. This measures what the trained model actually uses.
    """
    model = model.to(device).eval()
    seqs = dataset.data[:n_examples].to(device)
    _, caches = model.run_with_cache(seqs)
    return {
        li: float(caches[li]["delta"].mean())
        for li, layer in enumerate(model.layers)
        if isinstance(layer, SimpleMambaBlock)
    }


def _timescales(A_bar_diag: np.ndarray) -> list[float]:
    """τ = -1/log|λ| per entry (0 for λ≈0, inf for |λ|≥1)."""
    out = []
    for mag in np.abs(A_bar_diag):
        if mag < 1e-8:
            out.append(0.0)
        elif mag >= 1.0:
            out.append(float("inf"))
        else:
            out.append(float(-1.0 / np.log(mag)))
    return out


def analyze_A_matrices(
    model: HybridLM,
    delta_ref: float = 0.1,
    delta_per_layer: dict[int, float] | None = None,
    init_model: HybridLM | None = None,
    init_delta_per_layer: dict[int, float] | None = None,
) -> list[EigenResult]:
    """
    For every SimpleMambaBlock, the memory timescale of each state dim. The
    SSM is diagonal, so the eigenvalues of Ā = exp(Δ·A) are just its diagonal
    entries, and τ_n = 1 / (Δ·|A_n|). If delta_per_layer (from
    empirical_mean_delta) is given, it overrides delta_ref — strongly
    recommended.

    The timescale depends on both A and Δ, and training can change either.
    To show what training changed, the same is computed for the model at
    initialisation (init_model, e.g. the step-1 checkpoint) with ITS mean Δ
    (init_delta_per_layer). Without init_model, A at initialisation (1..N per
    channel) is used with init_delta_per_layer, or with the trained Δ if that
    is missing too.

    Returns one EigenResult per Mamba layer (skips Attention layers).
    """
    results = []
    for layer_idx, layer in enumerate(model.layers):
        if not isinstance(layer, SimpleMambaBlock):
            continue

        A = -torch.exp(layer.A_log.detach().float().cpu())   # (D_inner, N), negative
        A_mean = A.mean(dim=0)                          # (N,) — average over channels
        A_std  = A.std(dim=0)                           # (N,)
        if init_model is not None:
            A_init = -torch.exp(init_model.layers[layer_idx].A_log.detach().float().cpu())
            A_init = A_init.mean(dim=0)                 # (N,)
        else:
            A_init = -torch.arange(1, A.shape[1] + 1, dtype=torch.float32)   # (N,)

        dref = (delta_per_layer.get(layer_idx, delta_ref)
                if delta_per_layer else delta_ref)
        dinit = (init_delta_per_layer.get(layer_idx, dref)
                 if init_delta_per_layer else dref)

        A_bar_diag = torch.exp(dref * A_mean).numpy()   # (N,)
        order = np.argsort(-np.abs(A_bar_diag))
        A_bar_init = torch.exp(dinit * A_init).numpy()  # (N,)
        A_bar_init = A_bar_init[np.argsort(-np.abs(A_bar_init))]

        results.append(EigenResult(
            layer=layer_idx,
            eigenvalue_magnitudes=np.abs(A_bar_diag)[order].tolist(),
            decay_timescales=_timescales(A_bar_diag[order]),
            init_timescales=_timescales(A_bar_init),
            mean_delta=float(dref),
            A_mean=A_mean.tolist(),
            A_std=A_std.tolist(),
            init_mean_delta=float(dinit),
        ))

    return results


# ---------------------------------------------------------------------------
# 2. Decoding B from h_t
# ---------------------------------------------------------------------------

PROBE_READS = ("keyed", "full")


@dataclass
class ProbeResult:
    """Multiclass decoding of the IDENTITY of B (the token to be recalled)
    from the SSM state of one Mamba layer at one position — a balanced 64-way
    problem where chance is 1/64 and every example is usable."""
    layer: int              # index in HybridLM.layers (Mamba layers only)
    position: int           # sequence position where h is read
    read: str               # 'keyed' or 'full' — see probe_state
    accuracy: float         # cross-validated multiclass decode accuracy
    chance: float           # 1 / vocab_size
    n_examples: int


def _cv_decode(X: np.ndarray, y: np.ndarray, n_splits: int, n_pca: int | None) -> float:
    """Cross-validated accuracy of a multinomial logistic regression."""
    n_folds = n_splits if np.bincount(y).min() >= n_splits else 2
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    steps = [StandardScaler()]
    if n_pca is not None:
        n_comp = min(n_pca, X.shape[1], int(len(X) * (n_folds - 1) / n_folds) - 1)
        steps.append(PCA(n_components=n_comp, random_state=0))
    steps.append(LogisticRegression(max_iter=2000, C=1.0))
    preds = cross_val_predict(make_pipeline(*steps), X, y, cv=cv)
    return float((preds == y).mean())


def probe_state(
    model: HybridLM,
    dataset,
    probe_positions: list[int],
    n_examples: int = 2000,
    device: str = "cpu",
    n_splits: int = 5,
    batch_size: int = 64,
    reads: tuple[str, ...] = PROBE_READS,
    n_pca: int = 64,
) -> list[ProbeResult]:
    """
    For each Mamba layer and each position, fit a cross-validated multinomial
    logistic regression that decodes the identity of B (dataset.targets) from
    the SSM state h at that position, read in one of two ways.

    The state is a key–value memory. At each step the block adds the current
    input to h along a write key (B_t), and reads h back along a read key
    (C_t). Both keys are computed from the last few tokens (through the
    conv), so B can be written under a key that reflects A, and every other
    token is written into the same state too. A read along the matching key
    pulls B back out; a read along any other key mostly returns the other
    tokens.

      'keyed' — h_p · C'_{L-1}: the state at position p read with the read
                key of the trigger step (the second A), i.e. what the trigger
                would retrieve from that state. D_inner features. The key C'
                is taken from a copy of the sequence in which B is replaced
                by the foil B': in a layer above an attention layer, the
                trigger's own key already contains B (attention copied it
                there), and B would leak into the probe through the key.
      'full'  — the whole state h_p, no key: standardised and reduced to
                `n_pca` principal components inside each fold. This can only
                find B where B dominates the state, e.g. right after it was
                written, and misses it once other writes pile on top.

    A 'full' probe at chance does NOT mean B is absent from the state; the
    'keyed' probe is the one that tests that. Positions before the [A, B]
    bigram must decode at chance under both reads (negative control).

    Use enough examples for ~30 per class (n_examples ≈ 2000 at vocab 64).
    dataset must be a fixed-distance InductionDataset (uses .data, .targets,
    .foils, .first_positions).
    """
    from patch import make_corrupted

    model = model.to(device)
    model.eval()
    n = min(n_examples, len(dataset))
    vocab_size = dataset.vocab_size
    first_A_pos = int(dataset.first_positions[0])

    mamba_layer_indices = [
        i for i, layer in enumerate(model.layers)
        if isinstance(layer, SimpleMambaBlock)
    ]
    y = dataset.targets[:n].numpy()

    feats: dict[tuple[int, int, str], list[np.ndarray]] = {
        (li, p, r): [] for li in mamba_layer_indices for p in probe_positions for r in reads
    }
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            seqs = dataset.data[start:end]
            _, caches = model.run_with_cache(seqs.to(device))
            if "keyed" in reads:
                # Same sequences with B → B': source of a read key free of B
                twins = make_corrupted(seqs, first_A_pos, dataset.foils[start:end], "B")
                _, twin_caches = model.run_with_cache(twins.to(device))
            for li in mamba_layer_indices:
                h = caches[li]["h"].float()             # (B, L, Di, N)
                if "keyed" in reads:
                    C_trigger = twin_caches[li]["C_t"][:, -1].float()   # (B, N)
                for p in probe_positions:
                    if "keyed" in reads:
                        y_p = torch.einsum("bdn,bn->bd", h[:, p], C_trigger)   # (B, Di)
                        feats[(li, p, "keyed")].append(y_p.cpu().numpy())
                    if "full" in reads:
                        feats[(li, p, "full")].append(h[:, p].flatten(1).cpu().numpy())

    results = []
    for (li, p, read), chunks in feats.items():
        X = np.concatenate(chunks, axis=0)
        acc = _cv_decode(X, y, n_splits, n_pca if read == "full" else None)
        results.append(ProbeResult(
            layer=li, position=p, read=read, accuracy=acc,
            chance=1.0 / vocab_size, n_examples=int(n),
        ))
    return results


# ---------------------------------------------------------------------------
# 3. State-dim ablation
# ---------------------------------------------------------------------------

@dataclass
class AblationResult:
    layer: int
    ablated_dims: list[int]
    baseline_accuracy: float
    val_accuracy: float
    accuracy_drop: float
    kind: str = "top"       # 'top' (most important dims) or 'random' (control)
    baseline_logit_diff: Optional[float] = None
    logit_diff: Optional[float] = None


def _silence_dims(model: HybridLM, layer: int, dims: list[int]) -> HybridLM:
    """
    Copy of `model` with SSM state dims `dims` of Mamba layer `layer` silenced:
      1. A_log[:, dims] = +50 → A = -exp(50) → Ā = exp(Δ·A) ≈ 0
         (no persistent memory in those dims)
      2. the C_t read weights for those dims in x_proj are zeroed
         (so those dims never contribute to the SSM output y_t = C_t · h_t)
    """
    assert isinstance(model.layers[layer], SimpleMambaBlock), (
        f"Layer {layer} is not a SimpleMambaBlock; cannot ablate SSM dims"
    )
    ablated = copy.deepcopy(model)
    tgt = ablated.layers[layer]
    with torch.no_grad():
        tgt.A_log[:, dims] = 50.0
        # x_proj output layout: [dt_rank | d_state (B_t) | d_state (C_t)]
        c_start = tgt.dt_rank + tgt.d_state
        tgt.x_proj.weight[c_start + torch.tensor(dims), :] = 0.0
    return ablated


def rank_state_dims(
    model: HybridLM,
    dataset,
    layer: int,
    n_examples: int = 200,
    device: str = "cpu",
    offset: int = 0,
) -> list[float]:
    """
    Importance of each SSM state dim of Mamba layer `layer`: the drop in
    logit difference when that dim alone is silenced. Logit difference, not
    accuracy, because accuracy stays at 100% until the margin is gone.

    Use examples (`offset`) that ablate_state_dims will not evaluate, so that
    picking the top dims and measuring their effect use different data.
    """
    model = model.to(device)
    model.eval()
    _, base_ld = eval_induction(model, dataset, n_examples, device, offset=offset)
    drops = []
    for d in range(model.config.d_state):
        _, ld = eval_induction(_silence_dims(model, layer, [d]), dataset,
                               n_examples, device, offset=offset)
        drops.append(base_ld - ld)
    return drops


def ablate_state_dims(
    model: HybridLM,
    dataset,
    layer: int,
    dims: list[int],
    n_examples: int = 200,
    device: str = "cpu",
    kind: str = "top",
) -> AblationResult:
    """
    Measure induction accuracy and logit difference when SSM state dims
    `dims` in Mamba layer `layer` are silenced (see _silence_dims). The
    original model is not modified.
    """
    model = model.to(device)
    model.eval()
    baseline_acc, baseline_ld = eval_induction(model, dataset, n_examples, device)
    ablated_acc, ablated_ld = eval_induction(_silence_dims(model, layer, dims),
                                             dataset, n_examples, device)
    return AblationResult(
        layer=layer,
        ablated_dims=dims,
        baseline_accuracy=baseline_acc,
        val_accuracy=ablated_acc,
        accuracy_drop=baseline_acc - ablated_acc,
        kind=kind,
        baseline_logit_diff=baseline_ld,
        logit_diff=ablated_ld,
    )


def state_dim_ablations(
    model: HybridLM,
    dataset,
    n_examples: int = 200,
    n_random: int = 5,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple[list[AblationResult], dict[int, list[float]]]:
    """
    For every Mamba layer: rank the state dims by their effect when silenced
    alone (on examples n_examples .. 2·n_examples), then silence the top two
    together and, as a control, `n_random` random pairs (on the first
    n_examples). If random pairs hurt as much as the top pair, the top dims
    are not special.
    """
    rng = np.random.default_rng(seed)
    d_state = model.config.d_state
    ablations: list[AblationResult] = []
    importance: dict[int, list[float]] = {}
    for li, layer in enumerate(model.layers):
        if not isinstance(layer, SimpleMambaBlock):
            continue
        drops = rank_state_dims(model, dataset, li, n_examples, device, offset=n_examples)
        importance[li] = drops
        top2 = np.argsort(-np.array(drops))[:2].tolist()
        abl = ablate_state_dims(model, dataset, li, top2, n_examples, device, kind="top")
        ablations.append(abl)
        rand = []
        for _ in range(n_random):
            dims = sorted(rng.choice(d_state, size=2, replace=False).tolist())
            rand.append(ablate_state_dims(model, dataset, li, dims, n_examples, device,
                                          kind="random"))
        ablations += rand
        if verbose:
            print(f"     L{li} top dims {top2}: acc {abl.baseline_accuracy:.3f} → "
                  f"{abl.val_accuracy:.3f} | {n_random} random pairs: mean acc "
                  f"{np.mean([r.val_accuracy for r in rand]):.3f}")
    return ablations, importance


# ---------------------------------------------------------------------------
# 4. Pathway ablation: SSM memory vs conv
# ---------------------------------------------------------------------------

PATHWAY_CONDITIONS: dict[str, dict[str, bool]] = {
    "intact":            {"memory": False, "conv": False},
    "no_memory":         {"memory": True,  "conv": False},
    "no_conv":           {"memory": False, "conv": True},
    "no_memory_no_conv": {"memory": True,  "conv": True},
}


@dataclass
class PathwayResult:
    layers: list[int]       # Mamba layers the ablation was applied to
    condition: str          # key of PATHWAY_CONDITIONS
    accuracy: float
    logit_diff: float


def pathway_ablation(
    model: HybridLM,
    dataset,
    n_examples: int = 300,
    device: str = "cpu",
) -> list[PathwayResult]:
    """
    A Mamba block can move information between positions in two ways: the
    recurrent state ('memory') and the depthwise conv, which sees the
    previous d_conv-1 tokens. For each Mamba layer on its own, and for all
    Mamba layers together, switch off one, the other, or both, and measure
    induction accuracy.

    Reading the result for one layer:
      no_memory ≈ intact, no_conv ≪ intact → the layer's job needs only the
          last few tokens (e.g. 'which token came just before me');
      no_memory ≪ intact                  → the layer carries information
          over a long range in its state;
      only no_memory_no_conv ≪ intact     → either pathway can do the job.

    These are zero-ablations of a trained model, so a drop shows the pathway
    is needed by THIS model; it does not show the task is unsolvable without it.
    """
    model = model.to(device)
    model.eval()
    mamba_layers = [i for i, l in enumerate(model.layers)
                    if isinstance(l, SimpleMambaBlock)]
    layer_sets = [[i] for i in mamba_layers]
    if len(mamba_layers) > 1:
        layer_sets.append(mamba_layers)

    results = []
    for layers in layer_sets:
        for cond, flags in PATHWAY_CONDITIONS.items():
            with mamba_ablation(model, layers=layers, **flags):
                acc, ld = eval_induction(model, dataset, n_examples, device)
            results.append(PathwayResult(layers=layers, condition=cond,
                                         accuracy=acc, logit_diff=ld))
    return results


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def save_analysis(
    eigen: list[EigenResult],
    probes: list[ProbeResult],
    ablations: list[AblationResult],
    pathways: list[PathwayResult],
    path: str | Path,
    layer_types: list[str] | None = None,
    dim_importance: dict[int, list[float]] | None = None,
) -> None:
    import dataclasses
    out = {
        "layer_types": layer_types,
        "eigen":    [dataclasses.asdict(r) for r in eigen],
        "probe":    [dataclasses.asdict(r) for r in probes],
        "ablation": [dataclasses.asdict(r) for r in ablations],
        "pathway":  [dataclasses.asdict(r) for r in pathways],
        # layer → logit-diff drop when each state dim alone is silenced
        "dim_importance": {str(k): v for k, v in (dim_importance or {}).items()},
    }
    Path(path).write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from train import default_hybrid_config
    from data import InductionDataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--init_ckpt", default=None,
                        help="checkpoint at initialisation (e.g. the step-1 formation "
                             "checkpoint), for the timescale comparison")
    parser.add_argument("--layer_pattern", default="MAMA")
    parser.add_argument("--vocab_size", type=int, default=64)
    parser.add_argument("--seq_len",   type=int, default=64)
    parser.add_argument("--n_examples", type=int, default=2000)
    parser.add_argument("--out", default="results/analysis.json")
    args = parser.parse_args()

    cfg = default_hybrid_config(vocab_size=args.vocab_size,
                                layer_pattern=args.layer_pattern)

    def _load(path):
        m = HybridLM(cfg)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        return m.eval()

    model = _load(args.ckpt)
    init_model = _load(args.init_ckpt) if args.init_ckpt else None

    # Fixed-distance dataset → known critical positions for probing
    d_probe = args.seq_len - 16
    probe_ds = InductionDataset(args.n_examples, seq_len=args.seq_len,
                                vocab_size=args.vocab_size, seed=99,
                                min_dist=d_probe, max_dist=d_probe)
    first_B = int(probe_ds.first_positions[0]) + 1

    print("Timescales (empirical Δ)...")
    deltas = empirical_mean_delta(model, probe_ds)
    init_deltas = empirical_mean_delta(init_model, probe_ds) if init_model else None
    eigen = analyze_A_matrices(model, delta_per_layer=deltas, init_model=init_model,
                               init_delta_per_layer=init_deltas)

    positions = [first_B - 2, first_B, (first_B + args.seq_len - 1) // 2,
                 args.seq_len - 2]
    print(f"Decoding B identity from h at positions {positions} "
          f"(pos {first_B - 2} is a pre-bigram negative control)...")
    probes = probe_state(model, probe_ds, probe_positions=positions,
                         n_examples=args.n_examples)
    for pr in sorted(probes, key=lambda p: (p.layer, p.read, p.position)):
        print(f"  L{pr.layer} {pr.read:5s} pos {pr.position:3d}: {pr.accuracy:.3f}")

    print("State-dim ablation (top 2 dims vs random pairs)...")
    ablations, importance = state_dim_ablations(model, probe_ds)

    print("Pathway ablation (SSM memory vs conv)...")
    pathways = pathway_ablation(model, probe_ds)
    for r in pathways:
        print(f"  L{r.layers} {r.condition:18s} acc {r.accuracy:.3f}")

    save_analysis(eigen, probes, ablations, pathways, args.out,
                  layer_types=[cfg.layer_type(i) for i in range(cfg.n_layers)],
                  dim_importance=importance)
    print(f"Saved to {args.out}")
