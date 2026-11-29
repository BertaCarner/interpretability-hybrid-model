"""
Pipeline orchestrator — "How do SSM and attention layers divide the labour of
in-context recall in a hybrid?"

Architectures (same d_model, d_state, n_heads, same two block types and the
same rotary position signal; block params are within ~13% of each other):
    hybrid_ma : M A M A   (Mamba first — the 'canonical' hybrid)
    hybrid_am : A M A M   (order control: does layer order change the circuit?)
    mamba     : M M M M   (pure-SSM baseline)
    attn      : A A A A   (pure-attention baseline)

Phases:
    python run_all.py --phase train      # Q0: train all archs, save formation ckpts
    python run_all.py --phase patch      # Q1: localisation (batched patch scan,
                                         #     both corruptions)
    python run_all.py --phase formation  # Q2: circuit crystallisation over training
    python run_all.py --phase distance   # Q3: memory limits + reliance on SSM state
    python run_all.py --phase analyze    # timescales / probes / ablations, every
                                         #     architecture with a Mamba layer
    python run_all.py --phase figures
    python run_all.py --phase all

Seeds:
    python run_all.py --phase all --seeds 42 43 44
Every output is tagged by seed (results/s42/…, figures/s42/…), so seeds never
overwrite each other; figures/figure_seeds_training.png overlays all seeds.
All analyses load the FINAL checkpoint, so every architecture is analysed
after the same number of training steps.

Resuming:
    Work that is already on disk is skipped: an architecture whose final
    checkpoint exists is not retrained, and an analysis whose output is newer
    than that checkpoint is not recomputed. Re-running the same command
    therefore continues an interrupted run. --force redoes everything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# ── Global experiment config ────────────────────────────────────────────────
VOCAB_SIZE  = 64
SEQ_LEN     = 64
N_STEPS     = 20_000         # pure Mamba needs ~8k steps to converge
BATCH_SIZE  = 64
N_EXAMPLES  = 96          # patching examples (batched)
N_PROBE     = 2_000       # probing examples (~30 per class at vocab 64)
N_DISTANCE  = 300         # examples per distance in the distance sweep
PATCH_DIST  = SEQ_LEN - 16   # fixed induction distance for patching (48)
CKPT_EVERY  = 250            # formation checkpoint cadence
CKPT_DENSE_EVERY = 25        # ...and around the jump in accuracy (see train.py)
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

ARCHS = {
    "hybrid_ma": "MAMA",
    "hybrid_am": "AMAM",
    "mamba":     "MMMM",
    "attn":      "AAAA",
}

FORCE       = False          # --force: redo work that is already on disk

RESULTS = Path("results")
FIGURES = Path("figures")
CKPTS   = RESULTS / "checkpoints"

for d in (RESULTS, FIGURES, CKPTS):
    d.mkdir(parents=True, exist_ok=True)


def _seed_tag(seed: int) -> str:
    return f"s{seed}"


def _run_name(arch: str, seed_tag: str) -> str:
    return f"{arch}_{seed_tag}"


def _seed_dirs(seed_tag: str) -> tuple[Path, Path]:
    """(results/<tag>, figures/<tag>) — per-seed analysis outputs and figures."""
    rdir, fdir = RESULTS / seed_tag, FIGURES / seed_tag
    rdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    return rdir, fdir


def _final_ckpt(arch: str, seed_tag: str) -> Path:
    return CKPTS / f"{_run_name(arch, seed_tag)}_final.pt"


def _already_trained(arch: str, seed_tag: str) -> bool:
    """A finished training run of the requested length is on disk."""
    log = RESULTS / f"{_run_name(arch, seed_tag)}_train_log.json"
    if FORCE or not (_final_ckpt(arch, seed_tag).exists() and log.exists()):
        return False
    return json.loads(log.read_text()).get("n_steps") == N_STEPS


def _up_to_date(arch: str, seed_tag: str, *outputs: Path) -> bool:
    """Every output exists and is at least as new as the final checkpoint,
    i.e. it was computed from the model that is on disk now."""
    ckpt = _final_ckpt(arch, seed_tag)
    if FORCE or not ckpt.exists():
        return False
    done = all(p.exists() and p.stat().st_mtime >= ckpt.stat().st_mtime
               for p in outputs)
    if done:
        print(f"{arch}: {', '.join(p.name for p in outputs)} already computed "
              "— skipping (use --force to redo)")
    return done


def _load_model(arch: str, seed_tag: str, which: str = "final"):
    from model import HybridLM
    from train import default_hybrid_config
    cfg = default_hybrid_config(vocab_size=VOCAB_SIZE, layer_pattern=ARCHS[arch])
    ckpt = CKPTS / f"{_run_name(arch, seed_tag)}_{which}.pt"
    if not ckpt.exists():
        sys.exit(f"Checkpoint not found: {ckpt}. Run --phase train first.")
    model = HybridLM(cfg)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    return model, cfg


def _load_init_model(arch: str, seed_tag: str):
    """The model after one training step (≈ initialisation), from the first
    formation checkpoint, or None if it is not on disk."""
    from model import HybridLM
    from train import default_hybrid_config
    ckpt = CKPTS / "formation" / f"{_run_name(arch, seed_tag)}_step000001.pt"
    if not ckpt.exists():
        return None
    cfg = default_hybrid_config(vocab_size=VOCAB_SIZE, layer_pattern=ARCHS[arch])
    model = HybridLM(cfg)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.eval()


# ---------------------------------------------------------------------------
# Phase 1: train all four architectures
# ---------------------------------------------------------------------------

def phase_train(seed: int, seed_tag: str) -> None:
    from model import HybridLM
    from train import default_hybrid_config, train, detect_phase_transition

    _, fdir = _seed_dirs(seed_tag)
    for arch, pattern in ARCHS.items():
        run_name = _run_name(arch, seed_tag)
        print("=" * 60)
        print(f"PHASE 1 — Training {arch} ({pattern}) | seed {seed} | {DEVICE}")
        print("=" * 60)
        if _already_trained(arch, seed_tag):
            print(f"{arch}: found {_final_ckpt(arch, seed_tag)} ({N_STEPS:,} steps) "
                  "— skipping (use --force to retrain)\n")
            continue

        cfg = default_hybrid_config(vocab_size=VOCAB_SIZE, layer_pattern=pattern)
        # Seed BEFORE building the model: the initial weights must depend on
        # the seed too, not only the training data (train() seeds later).
        torch.manual_seed(seed)
        model = HybridLM(cfg)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{arch}: {n_params:,} params | pos_encoding={cfg.pos_encoding}")

        results = train(
            model,
            vocab_size=VOCAB_SIZE,
            seq_len=SEQ_LEN,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            seed=seed,
            device=DEVICE,
            results_dir=str(RESULTS),
            figures_dir=str(fdir),
            run_name=run_name,
            ckpt_every=CKPT_EVERY,
            ckpt_dense_every=CKPT_DENSE_EVERY,
            loss_mode="dense",     # LM loss on repeated bigrams — see data.py
            n_pairs=4,
        )
        pt = detect_phase_transition(results["log"])
        print(f"{arch}: phase transition ≈ step {pt} | "
              f"best val acc {results['best_val_acc']:.3f}\n")


# ---------------------------------------------------------------------------
# Phase 2 (Q1): localisation via batched activation patching
# ---------------------------------------------------------------------------

def phase_patch(seed: int, seed_tag: str) -> None:
    from data import InductionDataset
    from patch import CORRUPTIONS, run_patch_experiment, save_patch_results

    rdir, _ = _seed_dirs(seed_tag)
    # Fixed-distance eval set → aligned critical positions → batched scan
    ds = InductionDataset(N_EXAMPLES, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE,
                          seed=99, min_dist=PATCH_DIST, max_dist=PATCH_DIST)
    meta = {"first_A_pos": int(ds.first_positions[0]),
            "patch_dist": PATCH_DIST, "seq_len": SEQ_LEN}
    (rdir / "patch_meta.json").write_text(json.dumps(meta, indent=2))

    for arch in ARCHS:
        print("=" * 60)
        print(f"PHASE 2 — Patching {arch}")
        print("=" * 60)
        if _up_to_date(arch, seed_tag, *(rdir / f"patch_{arch}_{c}.json"
                                         for c in CORRUPTIONS)):
            continue
        model, _ = _load_model(arch, seed_tag)

        # Sanity gate: don't interpret a circuit that doesn't exist
        with torch.no_grad():
            logits = model.to(DEVICE)(ds.data[:64].to(DEVICE))[:, -1, :]
            acc = (logits.argmax(-1).cpu() == ds.targets[:64]).float().mean().item()
        print(f"quick val acc @ d={PATCH_DIST}: {acc:.2f}")
        if acc < 0.5:
            print(f"WARNING: {arch} has not learned induction at this distance; "
                  "its heatmap is not interpretable as a circuit.")

        for corruption in CORRUPTIONS:
            print(f"-- corrupt {corruption} --")
            # One chunk: the scan needs one forward pass per (layer,
            # component, position) per chunk, whatever the chunk size.
            pg = run_patch_experiment(model, ds, n_examples=N_EXAMPLES,
                                      batch_size=N_EXAMPLES,
                                      device=DEVICE, verbose=True,
                                      corruption=corruption)
            save_patch_results(pg, rdir / f"patch_{arch}_{corruption}.json")

            top = []
            for comp, grid in pg.grids.items():
                mask = torch.isfinite(grid)
                for li, pos in mask.nonzero(as_tuple=False).tolist():
                    top.append((float(grid[li, pos]), li, pos, comp))
            print("Top patching locations:")
            for val, li, pos, comp in sorted(top, reverse=True)[:5]:
                print(f"  L{li}({pg.layer_types[li]}) pos={pos:3d} {comp:8s} rec={val:.3f}")
        print()


# ---------------------------------------------------------------------------
# Phase 3 (Q2): circuit formation over training checkpoints
# ---------------------------------------------------------------------------

def phase_formation(seed: int, seed_tag: str) -> None:
    from train import default_hybrid_config
    from formation import list_formation_checkpoints, run_formation_analysis
    from pieces import run_circuit_pieces, thin_steps

    rdir, _ = _seed_dirs(seed_tag)
    for arch in ARCHS:
        run_name = _run_name(arch, seed_tag)
        print("=" * 60)
        print(f"PHASE 3 — Formation {arch}")
        print("=" * 60)
        cfg = default_hybrid_config(vocab_size=VOCAB_SIZE, layer_pattern=ARCHS[arch])
        if not _up_to_date(arch, seed_tag, rdir / f"formation_{arch}.json"):
            try:
                run_formation_analysis(
                    cfg, CKPTS, run_name,
                    seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE,
                    patch_dist=PATCH_DIST,
                    device=DEVICE,
                    out_path=rdir / f"formation_{arch}.json",
                    max_step=N_STEPS,
                )
            except FileNotFoundError as e:
                print(f"skipping {arch}: {e}")
                continue

        # Each piece of the circuit on its own (needs an attention layer)
        pieces_out = rdir / f"pieces_{arch}.json"
        if "A" not in ARCHS[arch] or _up_to_date(arch, seed_tag, pieces_out):
            continue
        log = json.loads((RESULTS / f"{run_name}_train_log.json").read_text())
        ckpts = [(s, p) for s, p in list_formation_checkpoints(CKPTS, run_name)
                 if s <= N_STEPS]
        keep = set(thin_steps([s for s, _ in ckpts], log.get("formation_dense_window")))
        run_circuit_pieces(
            cfg, torch.load(_final_ckpt(arch, seed_tag), map_location="cpu"),
            [(s, (lambda p=p: torch.load(p, map_location="cpu")))
             for s, p in ckpts if s in keep],
            run_name, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE,
            patch_dist=PATCH_DIST, device=DEVICE, out_path=pieces_out,
        )


# ---------------------------------------------------------------------------
# Phase 4 (Q3): distance sweep + reliance on SSM state
# ---------------------------------------------------------------------------

def phase_distance(seed: int, seed_tag: str) -> None:
    from distance import run_distance_sweep

    rdir, _ = _seed_dirs(seed_tag)
    for arch in ARCHS:
        print("=" * 60)
        print(f"PHASE 4 — Distance sweep {arch}")
        print("=" * 60)
        if _up_to_date(arch, seed_tag, rdir / f"distance_{arch}.json"):
            continue
        model, _ = _load_model(arch, seed_tag)
        run_distance_sweep(
            model,
            vocab_size=VOCAB_SIZE,
            trained_seq_len=SEQ_LEN,
            n_examples=N_DISTANCE,
            device=DEVICE,
            run_name=_run_name(arch, seed_tag),
            out_path=rdir / f"distance_{arch}.json",
        )


# ---------------------------------------------------------------------------
# Phase 5: timescales / probes / ablations on every arch with a Mamba layer
# ---------------------------------------------------------------------------

def phase_analyze(seed: int, seed_tag: str) -> None:
    from data import InductionDataset
    from analyze import (
        analyze_A_matrices, empirical_mean_delta, probe_state,
        state_dim_ablations, pathway_ablation, save_analysis,
    )

    rdir, _ = _seed_dirs(seed_tag)
    ds = InductionDataset(N_PROBE, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE, seed=99,
                          min_dist=PATCH_DIST, max_dist=PATCH_DIST)
    first_B = int(ds.first_positions[0]) + 1
    # Last read position is L-2: the state the trigger step RECEIVES. At the
    # trigger itself an attention layer may already have copied B in, which
    # would say nothing about what the state carried there.
    carried_pos = SEQ_LEN - 2
    positions = [first_B - 2, first_B, (first_B + SEQ_LEN - 1) // 2, carried_pos]

    for arch, pattern in ARCHS.items():
        if "M" not in pattern:
            continue
        print("=" * 60)
        print(f"PHASE 5 — Mechanistic analysis ({arch})")
        print("=" * 60)
        if _up_to_date(arch, seed_tag, rdir / f"analysis_{arch}.json"):
            continue
        model, cfg = _load_model(arch, seed_tag)
        init_model = _load_init_model(arch, seed_tag)

        print("1/4  Memory timescales: trained vs step 1 (≈ initialisation)...")
        deltas = empirical_mean_delta(model, ds, device=DEVICE)
        init_deltas = (empirical_mean_delta(init_model, ds, device=DEVICE)
                       if init_model is not None else None)
        for li, d in deltas.items():
            before = f"{init_deltas[li]:.4f} → " if init_deltas else ""
            print(f"     L{li} mean Δ {before}{d:.4f}")
        eigen = analyze_A_matrices(model, delta_per_layer=deltas, init_model=init_model,
                                   init_delta_per_layer=init_deltas)

        print(f"2/4  Decoding B from h at positions {positions} "
              f"(pos {first_B - 2} = pre-bigram negative control)...")
        probes = probe_state(model, ds, probe_positions=positions,
                             n_examples=N_PROBE, device=DEVICE)
        for pr in sorted(probes, key=lambda p: (p.layer, p.read, p.position)):
            print(f"     L{pr.layer} {pr.read:5s} read, pos {pr.position:3d}: decode acc "
                  f"{pr.accuracy:.3f} (chance {pr.chance:.3f})")

        print("3/4  State-dim ablation: top 2 dims vs random pairs...")
        ablations, importance = state_dim_ablations(model, ds, n_examples=200,
                                                    seed=seed, device=DEVICE)

        print("4/4  Pathway ablation (SSM memory vs conv)...")
        pathways = pathway_ablation(model, ds, device=DEVICE)
        for r in pathways:
            print(f"     L{r.layers} {r.condition:18s} acc {r.accuracy:.3f} "
                  f"LD {r.logit_diff:+.2f}")

        out = rdir / f"analysis_{arch}.json"
        save_analysis(eigen, probes, ablations, pathways, out,
                      layer_types=[cfg.layer_type(i) for i in range(cfg.n_layers)],
                      dim_importance=importance)
        print(f"Saved {out}\n")

    # Evidence for the circuit diagram (every architecture, attention-only too)
    from circuit_check import circuit_evidence
    for arch in ARCHS:
        out = rdir / f"circuit_{arch}.json"
        patch_files = {c: rdir / f"patch_{arch}_{c}.json" for c in ("A", "B")}
        if not all(p.exists() for p in patch_files.values()):
            print(f"{arch}: no patching results — circuit evidence skipped")
            continue
        if _up_to_date(arch, seed_tag, out):
            continue
        model, cfg = _load_model(arch, seed_tag)
        ev = circuit_evidence(cfg, model.state_dict(),
                              {c: json.loads(p.read_text()) for c, p in patch_files.items()},
                              seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE, patch_dist=PATCH_DIST)
        out.write_text(json.dumps(ev, indent=2))
        print(f"{arch}: recall with each layer skipped {ev['skip_accuracy']} → {out}")


# ---------------------------------------------------------------------------

def phase_figures(seed: int, seed_tag: str) -> None:
    from figures import make_all_figures, make_seed_summary
    rdir, fdir = _seed_dirs(seed_tag)
    print("=" * 60)
    print(f"PHASE 6 — Figures ({seed_tag})")
    print("=" * 60)
    make_all_figures(results_dir=str(rdir), figures_dir=str(fdir))
    make_seed_summary(results_dir=str(RESULTS), figures_dir=str(FIGURES))

    # The circuit diagram is only redrawn if every claim in it still holds
    from diagram import check_claims, plot_circuits
    failures = check_claims(RESULTS)
    if failures:
        print(f"\nWARNING: {len(failures)} claim(s) in diagram.py do not hold for "
              "these results; figure_circuits.png was not updated:")
        print("\n".join(failures))
    else:
        plot_circuits(str(FIGURES / "figure_circuits.png"))
        print("Saved figure_circuits.png (all diagram claims hold)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True,
                        choices=["train", "patch", "formation", "distance",
                                 "analyze", "figures", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="one or more seeds; each gets its own results/s<seed> "
                             "and figures/s<seed> (≥3 for error bars)")
    parser.add_argument("--arch", default="all",
                        choices=["all"] + list(ARCHS.keys()),
                        help="run a single architecture (cheap iteration)")
    parser.add_argument("--n_steps", type=int, default=None,
                        help="override N_STEPS for this invocation")
    parser.add_argument("--force", action="store_true",
                        help="redo training / analyses that are already on disk")
    args = parser.parse_args()

    if args.arch != "all":
        ARCHS = {args.arch: ARCHS[args.arch]}
    if args.n_steps is not None:
        N_STEPS = args.n_steps
    FORCE = args.force

    if DEVICE == "cpu" and args.phase in ("train", "all"):
        print("WARNING: no GPU found, running on CPU. A Mamba training step "
              "takes seconds on CPU, so a full run takes more than a day. On "
              "Kaggle: Settings → Accelerator → GPU, then restart the session.",
              flush=True)

    phases = {
        "train": phase_train, "patch": phase_patch, "formation": phase_formation,
        "distance": phase_distance, "analyze": phase_analyze, "figures": phase_figures,
    }
    order = (["train", "patch", "formation", "distance", "analyze", "figures"]
             if args.phase == "all" else [args.phase])
    for seed in args.seeds:
        for name in order:
            phases[name](seed, _seed_tag(seed))
