# Division of Labour in Hybrid Mamba–Transformer In-Context Recall

How do SSM and attention layers divide the labour of
in-context recall (induction) in a hybrid model?

> **This is Part 1.** It finds that the hybrid with a Mamba layer first
> learns the task about 6× sooner than any other architecture.
> [Part 2: Why does the Mamba-first hybrid learn induction sooner?](https://github.com/BertaCarner/why-mamba-first-learns-faster)
> continues from here with the same code and results, and tests why.

The task: a sequence contains a bigram `A B` once, and ends with `A` again.
The model must predict `B`. Solving it takes two steps, and the project asks
which layer type does each one:

- **matching**: find the place where `A` occurred before (know that "the token before `B` was `A`");
- **moving the answer**: carry `B` from there to the final position.

| Q | Question | Phase | Output |
|---|----------|-------|--------|
| Q1 | **Localisation**: where does each half of the circuit live? | `patch` | `figure_patching_heatmap_*.png`, `figure_arch_comparison.png` |
| Q2 | **Formation**: when does each half form during training? | `formation` | `figure_pieces_seeds.png`, `figure_formation_*.png` |
| Q3 | **Memory limits**: at what A₁…A₂ distance does recall fail, and is the SSM state what bridges the distance? | `distance` | `figure_distance_seeds.png`, `figure_distance.png` |
| | **Pathways**: does a Mamba layer contribute through its recurrent state or its convolution? | `analyze` | `figure_pathway_ablation.png`, `figure_probe_decoding.png`, `figure_ablation.png`, `figure_timescales.png` |

Four architectures, trained identically (d_model=128, 4 layers, same data):
`MAMA` (hybrid, Mamba-first), `AMAM` (order control), `MMMM` (pure SSM),
`AAAA` (pure attention).

All four are built from the same two blocks, so they differ only in layer
order. Attention layers get position from rotary embeddings (RoPE) in every
architecture. An attention block has ~132k parameters and a Mamba block ~117k.

## Results

Every architecture was trained with three seeds (42, 43, 44). Figures marked
*seed 42* show one seed; the other two agree, and the tables give all three.
The per-seed figures are in [`figures/s42`](figures/s42),
[`figures/s43`](figures/s43) and [`figures/s44`](figures/s44).

### In short

- **Both hybrids split the work the same way.** Mamba's short convolution
  does the "previous token" step: at the position of `B` it writes "the token
  before me was `A`". An attention head does the rest: from the final `A` it
  finds the position marked "after `A`" and copies the `B` it finds there.
  The Mamba layers' long-range memory (their recurrent state) is not used.
- **Putting a Mamba layer first makes induction appear about 6× sooner.**
  MAMA reaches 50% recall around step 750; every other model needs 4,500 to
  7,900 steps.
- **The circuit forms piece by piece, and the lookup comes last.** Measured
  one at a time, the previous-token step and the copy form before the jump
  in accuracy; the attention head starts looking at the right place only as
  recall jumps. In MAMA the convolution gives the previous-token step a head
  start from the very first training step.
- **The SSM memory only matters beyond the training length.** Switched off,
  the hybrids still recall perfectly on sequences like the ones they were
  trained on. On sequences 2 to 3 times longer, MAMA loses 6 to 24 points
  without it; AMAM changes less.
- **Without attention, the SSM state does the whole job**, as a key–value
  memory: it stores the pair `A → B` and the final `A` reads `B` back out.
  Pure Mamba is the slowest to learn the task fully, but at the longest
  distance tested (4× the training length) it recalls best on average.

### How fast each model learns

![Validation accuracy against training step, one line per seed](figures/figure_seeds_training.png)

Each line is one training run. All four models end up solving the task.
The hybrids and pure attention get there in a sudden jump, after thousands
of steps at chance; pure Mamba climbs more slowly. The big difference is
*when* recall takes off. Step at which it reaches 50%:

| Model | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| MAMA (hybrid, Mamba first) | 750 | 800 | 750 |
| AMAM (hybrid, attention first) | 5,200 | 4,700 | 4,550 |
| AAAA (pure attention) | 5,950 | 5,950 | 7,200 |
| MMMM (pure Mamba) | 7,450 | 7,900 | 6,800 |

### Q1 — Who does what

![Diagram of the circuit in each architecture](figures/figure_circuits.png)

Each row is a layer. An arrow shows information moving from one position in
the sequence to another; a loop shows a layer working on a position using
only that position. Solving the task takes two moves:

1. **Previous token** (orange): copy `A₁` into the position of `B`, so that
   `B`'s position carries the label "comes after `A`". In both hybrids a
   Mamba convolution does this. It only looks at the last 3 tokens, which is
   exactly what this step needs. In pure attention, an attention head does
   the same job.
2. **Induction** (blue): at the final `A`, an attention head searches the
   sequence for a position labelled "after `A`", finds `B`, and copies it to
   the output.

The two hybrids use the same circuit in different layers. In AMAM the
convolution that does the previous-token step is in L1, so the induction
head is the attention layer after it, L2. Its first attention layer is still
needed: it works on `A₁` and `B` in their own positions before the
convolution moves `A₁` across.

Some layers end up with no role. In MAMA and AAAA, the attention layer just
above the induction head (L3 and L2) only looks at the final position
itself: it strengthens an answer that is already there, and recall stays at
100% without it.

The layout is drawn by hand, but each arrow, loop and note is checked
against the data. [`diagram.py`](diagram.py) lists the evidence for each one
(patching, attention pattern, recall with the layer skipped) and the seeds it
must hold in, and refuses to draw the figure if any check fails.
The evidence is computed by [`circuit_check.py`](circuit_check.py) and stored
in `results/<seed>/circuit_<arch>.json`. The footnotes give the per-seed
variations.

**Evidence 1: activation patching** (seed 42)

![Best patching recovery per component and architecture](figures/s42/figure_arch_comparison.png)

Each cell asks: if this one activation is restored from a clean run into a
corrupted one, how much of the right answer comes back (1 = all of it)?
Left column of each panel: `B` is corrupted, so a dark cell is on the path
that carries the answer. Right column: `A₁` is corrupted, so a dark cell is on
the path that does the matching. In MAMA, the Mamba L0 output at `B`
restores the matching completely, and L1 attention's key at `B` (matching)
and value at `B` (answer) restore everything. The SSM state `h` of every
hybrid layer restores nothing.

**Evidence 2: switching a Mamba pathway off** (seed 42)

![Recall with the SSM memory or the convolution switched off](figures/s42/figure_pathway_ablation.png)

A Mamba block moves information between positions in two ways: its
recurrent state (any distance) and a short convolution (the last 3 tokens).
Recall accuracy with one of them switched off:

| Switched off | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| MAMA, convolution of L0 | 2% | 1% | 1% |
| MAMA, SSM memory of every Mamba layer | 100% | 100% | 100% |
| AMAM, convolution of L1 | 31% | 25% | 7% |
| AMAM, SSM memory of every Mamba layer | 100% | 100% | 100% |
| MMMM, SSM memory of every layer | 1% | 1% | 0% |
| MMMM, convolution of every layer | 1% | 1% | 2% |

Chance is 1.6%. The hybrids need the convolution and not the memory. In AMAM
some recall survives without the convolution, so another path does part of
the previous-token step; in seed 43 patching shows its first attention layer
moving part of `A₁` to `B`. Pure Mamba needs both pathways, and every one of
its layers contributes part of the effect.

**Evidence 3: skipping a whole layer**

Recall when one layer is skipped altogether (the block passes its input on
unchanged), seeds 42 / 43 / 44:

| Model | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| MAMA | 1 / 1 / 1% | 0 / 1 / 1% | 100 / 100 / 100% | 100 / 100 / 100% |
| AMAM | 3 / 1 / 1% | 35 / 91 / 2% | 2 / 2 / 1% | 100 / 100 / 100% |
| AAAA | 2 / 1 / 2% | 1 / 2 / 0% | 100 / 100 / 100% | 100 / 100 / 100% |
| MMMM | 2 / 3 / 2% | 9 / 46 / 64% | 52 / 43 / 86% | 94 / 5 / 7% |

The hybrids and pure attention need the layers of their circuit (L0 and L1
in MAMA and AAAA; L0, L1 and L2 in AMAM, though seed 43 can do without L1)
and nothing above them. Pure Mamba needs L0 and the layer
whose state carries the pair (L1 in seed 42, L3 in seeds 43 and 44), and the
rest help part of the way.

### Q2 — When each piece forms

Patching cannot answer this on its own. It measures how much a component
changes the final answer, and in a chain of steps no step changes the answer
until all of them exist. So in `figure_formation_*.png` every patching curve
rises at the same moment, whatever formed first.

Instead, [`pieces.py`](pieces.py) finds the induction head in the trained
model, follows it back through the training checkpoints, and measures each
piece of the circuit without going through the others:

- **Previous token** (orange, dashed): just before the head's layer, can
  `A₁` be read off the position the head will look up? (A linear probe;
  1 = always.)
- **Matching** (blue): how much of the head's attention at the final `A`
  lands on that position.
- **Copying** (pink, dash-dot): if the head is forced to look at that
  position, how often is the answer `B`? This tests the copy on its own,
  whatever the head would choose to look at.
- **Behaviour** (black): recall accuracy.

![Each piece of the circuit over training, aligned on 50% recall, three seeds](figures/figure_pieces_seeds.png)

The x-axis is aligned on the step where recall reaches 50% in each seed, so
a curve that rises left of the grey line formed *before* the model could do
the task. Step at which each piece is halfway formed, relative to that
moment (negative = before; seeds 42 / 43 / 44):

| Model | Previous token | Copying | Matching |
|---|---|---|---|
| MAMA | −33 / −32 / −21 | −129 / −99 / −115 | +71 / +46 / +57 |
| AMAM | −278 / −410 / −451 | −89 / −42 / −109 | +73 / +93 / +46 |
| AAAA | −209 / −326 / −724 | −67 / −88 / −437 | +56 / +83 / +174 |

- **Matching comes last, in every run.** The head's attention is halfway
  onto the right position only after recall has passed 50%. The last thing
  to fall into place is the head learning *where to look*.
- **Copying forms before matching.** In every run, forcing the head to look
  at the right position gives the right answer half the time 40 to 440
  steps before the jump: the head knows what to do with what it reads
  before it knows where to read.
- **The previous-token step depends on the architecture.** When attention
  comes first (AAAA, AMAM), it is the first piece to form, 200 to 720 steps
  ahead. In MAMA the convolution does part of it from the start: with the
  initial random weights, `A₁` can already be read at `B`'s position 13–15%
  of the time, against 3–6% when attention comes first (chance is 1.6%).
  That head start is a likely reason MAMA learns about 6× sooner, but these
  runs do not prove it is the cause. [Part 2](https://github.com/BertaCarner/why-mamba-first-learns-faster)
  tests it.

### Q3 — Memory limits

![Recall against distance, with and without SSM memory, three seeds](figures/figure_distance_seeds.png)

Training sequences are 64 tokens long, so `A₁` and the final `A` are at most
62 tokens apart. Left: recall as that distance grows. Right: the same with
the SSM memory switched off in every Mamba layer (pure attention has none,
so it is missing). The line is the mean over seeds and the band runs from
the lowest to the highest seed.

| Recall at distance 192 (3× training length) | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| MAMA | 62% | 74% | 80% |
| MAMA, SSM memory off | 38% | 58% | 57% |
| AMAM | 41% | 35% | 22% |
| AMAM, SSM memory off | 36% | 26% | 24% |
| MMMM | 53% | 71% | 94% |
| AAAA | 10% | 19% | 52% |

- Up to the training length every model recalls (almost) perfectly, and the
  hybrids do so without their SSM memory.
- Beyond it, everything degrades. Pure attention degrades fastest. The
  hybrids' memory, unused before, now helps: MAMA loses 16 to 24 points at
  distance 192 without it.
- At 2× the training length MAMA holds up best (92% on average, against
  89% for pure Mamba). At 4× (256 tokens) pure Mamba does: 59% on average
  against 44% for MAMA, but it varies a lot between seeds (35% to 84%).

### Pure Mamba: the state as a key–value memory (seed 42)

![Decoding B from the SSM state, read with and without the trigger's key](figures/s42/figure_probe_decoding.png)

A linear probe tries to read `B` out of a Mamba layer's state. Just before
the final `A`, reading the whole state finds `B` only at chance level (at
most 3%). Reading it the way the final `A` does, with its *read key*, finds
it 21%, 40% and 58% of the time in seeds 42, 43 and 44. That is in L1 for
seed 42 and in L3 for the other two, the same layers that patching points
to. So `B` is still in the state, stored under a key, and only a read with
the right key brings it back out. The hybrids' state also stores `B` under
`A`'s key right after `B` (top-left panels), but it fades within a few
tokens and nothing reads it later.

## Run

```bash
pip install -r requirements.txt
python run_all.py --phase all --seeds 42            # one seed
python run_all.py --phase all --seeds 42 43 44      # three seeds
```

Phases can be run separately, in this order:
`train → patch → formation → distance → analyze → figures`.
`--arch hybrid_ma` restricts a phase to one architecture, and `--n_steps`
overrides the 20,000 training steps.

Outputs are kept per seed, so seeds never overwrite each other:

```
results/checkpoints/            model checkpoints (final, best, formation/)
results/<arch>_s42_train_log.json
results/s42/                    patch, formation, pieces, distance, analysis, circuit JSON
figures/s42/                    all figures for that seed
figures/figure_seeds_training.png, figure_*_seeds.png   figures that combine every seed
figures/figure_circuits.png     hand-drawn circuit diagram (python diagram.py)
```

The repository includes the results of the three-seed run that the
Results section describes (`results/`, without the checkpoints and the
large `formation_*.json` files), so `python run_all.py --phase figures
--seeds 42 43 44` and `python diagram.py` rebuild the figures without a GPU.

Every analysis loads the **final** checkpoint, so all architectures are
analysed after the same number of training steps. The seed sets both the
initial weights and the training data.

Work already on disk is skipped, so running the same command again continues
an interrupted run. `--force` redoes everything.

### On Kaggle

A GPU is required: on CPU a full run takes more than a day. In the notebook
settings choose *Accelerator → GPU* and turn *Internet* on, then:

```python
!git clone https://github.com/BertaCarner/interpretability-hybrid-model.git
%cd interpretability-hybrid-model
!python run_all.py --phase all --seeds 42
!zip -qr /kaggle/working/outputs.zip results figures -x "results/checkpoints/formation/*"
!zip -q /kaggle/working/outputs.zip results/checkpoints/formation/*_step000001.pt
```

The zip keeps the final and best checkpoints (2 MB each) and the step-1
checkpoints (used as "initialisation" by the timescale analysis), so analyses
can be re-run without a GPU. It leaves out the other formation checkpoints
(several hundred MB).

One seed takes about 3 hours on a Kaggle GPU, so three seeds need two
sessions: `--seeds 42 43` in one, `--seeds 44` in the other.

Check the first lines of the output before leaving it running:

- `PHASE 1 — Training hybrid_ma (MAMA) | seed 42 | cuda` must say `cuda`,
  not `cpu`;
- after 50 steps each training run prints how many minutes it still needs.

Use *Save Version → Save & Run All* so the session keeps running and
`outputs.zip` is stored with the notebook version. A version that hits
Kaggle's 12-hour limit is stopped before the zip step, so do not count on
getting its output.

If one session is not enough, run one architecture per notebook version by
adding `--arch hybrid_ma` (then `hybrid_am`, `mamba`, `attn`) to the
`run_all.py` line. Unzip the four `outputs.zip` files into the same folder
and build the cross-architecture figures there, which needs no GPU:

```bash
python run_all.py --phase figures --seeds 42
```

## How to read the main results

**Patching (Q1).** A clean sequence and a corrupted copy differ in one token.
One activation from the clean run is copied into the corrupted run, and
*recovery* is the fraction of the clean answer that comes back (1 = fully
restored, 0 = no effect). Two corruptions are used because each one exposes a
different half of the circuit:

- *Corrupt B* (replace `B` with another token): recovery shows the path that
  carries the answer.
- *Corrupt A₁* (replace the first `A`): the answer is still in the sequence
  but nothing marks it, so recovery shows the path that does the matching.

Patchable components: `resid` (block output, any layer), `h` (SSM state,
Mamba layers), `K`, `V`, `attn_out` (attention layers).

`figure_arch_comparison.png` shows, for each component, its best recovery
over positions. Mamba layers also get an `output*` row: patching `h` cannot
show what the convolution moved, and the block output can. That row skips
the corrupted token itself and A₂, where patching the residual stream
restores everything by construction.

**Formation (Q2).** The plots show the patching effect in logits, not the
recovery fraction. Before the model has learned anything there is almost no
logit difference to recover, so a fraction would divide by nearly zero.
Patching is done at four positions: A₁, B, the token after B and A₂. A model
can do the lookup one token after B (AMAM does), so B alone is not enough.

Checkpoints are saved every 250 steps, and every 25 steps around the jump in
accuracy: from 500 steps before accuracy starts to rise (5%) until 500 steps
after it reaches 95%. The jump can take only ~300 steps, so without the
extra checkpoints it would get one or two points. The train log records this
window as `formation_dense_window`, and the right-hand column of each
formation figure zooms in on it.

Because every patching curve rises together (see Q2 under Results), the
order in which the pieces form comes from `pieces.py` instead. It runs in
the same `formation` phase, on every checkpoint up to the end of the dense
window and then one every 2,500 steps, and writes
`results/<seed>/pieces_<arch>.json`. Pure Mamba has no attention head to
follow and is skipped.

**Pathway ablation.** A Mamba block can move information between positions
in two ways: its recurrent state (long range) and its depthwise convolution
(the previous 3 tokens). Each is switched off in turn. If recall survives
without the state but not without the convolution, that layer is only doing
short-range work such as "which token came just before me".

**Is B in the SSM state? (`figure_probe_decoding.png`)** A linear probe tries
to read the identity of `B` out of a Mamba layer's state. The state works
like a key–value memory: each token is added to it along a *write key*, and
read back along a *read key*, both computed from the last few tokens. `B` is
stored together with every other token in the sequence, and a read with the
matching key pulls it back out. So the probe is run two ways:

- *with the trigger's key*: the state read the way the final `A` reads it,
  i.e. what the model could retrieve from it. This is the test of whether
  `B` is stored;
- *whole state, no key*: only finds `B` while it dominates the state, right
  after it is written. Chance-level accuracy here does **not** mean `B` is
  gone.

The position before the bigram is a control and must be at chance.

**State-dim ablation.** Each state dim is silenced on its own to rank them
by importance, then the top two are silenced together and compared with
five random pairs. The ranking uses different examples from the test.

**Timescales.** A state dim forgets with a timescale of τ = 1 / (Δ·|A|)
tokens, where Δ is the input-dependent step size (measured on real data)
and A is learned. The figure compares the trained model with the step-1
checkpoint, which is effectively the initialisation. Training can change
the timescale through Δ, through A, or both.

**Distance (Q3).** Three panels: recall accuracy vs distance; the same with
the SSM state switched off; and how much the state that reaches the final
position changes when `B` is swapped for another token, relative to how
much it varies between unrelated sequences.

## Files

- `model.py`: HybridLM with arbitrary M/A layer patterns; explicit SSM scan so h_t is patchable; switches to ablate SSM memory / conv.
- `data.py`: induction task with controllable A₁…A₂ distance.
- `train.py`: training + formation checkpoints + phase-transition detection.
- `patch.py`: batched cross-architecture activation patching, two corruption protocols.
- `formation.py`: Q2: patching effect at critical positions across checkpoints.
- `pieces.py`: Q2: each piece of the induction circuit measured on its own across checkpoints.
- `distance.py`: Q3: distance sweep, with and without SSM memory.
- `analyze.py`: memory timescales, decoding probes, state-dim and pathway ablations.
- `circuit_check.py`: evidence for the circuit diagram (recall with each layer skipped, attention patterns, patching cells).
- `figures.py`: all figures computed from results.
- `diagram.py`: the circuit diagram (`figures/figure_circuits.png`); checks every element against the evidence before drawing.
- `val_profile.py`: per-distance accuracy table for one checkpoint.

## Limitations

- Small synthetic task and 4-layer models; nothing here is tested on a
  pretrained hybrid.
- Ablations set a pathway to zero in a trained model. A drop shows that this
  model needs the pathway, not that the task cannot be solved without it.
- Attention components are patched per layer, not per head. `pieces.py`
  follows a single head, chosen in the trained model.
- How fast induction appears depends on the position scheme. With RoPE the
  pure-attention model reached 50% accuracy at steps 5,950 to 7,200 (three
  seeds); in an earlier single-seed CPU test with learned absolute positions
  (`pos_encoding="learned"` in `default_hybrid_config`) it took about 4,300.
  MAMA's lead holds against both.
- Pure Mamba's jump is slow: going from 5% to 95% recall takes 6,000 to
  9,000 steps. Dense checkpoints stop 4,000 steps after accuracy starts to
  rise, so the end of its jump only has a checkpoint every 250 steps.
- Probes are linear and trained on 2,000 examples (about 30 per class), so a
  low accuracy is a lower bound on what the state holds.
