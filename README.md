# LPN-ARC — a Latent "World Model" for ARC-AGI-1 & ARC-AGI-2

A from-scratch implementation of a **Latent Program Network (LPN)** — a
world-model–style approach to the Abstraction and Reasoning Corpus. Instead of
predicting pixels with a single feed-forward pass, the model learns a *latent
space of programs* (transformation rules). At test time it **searches** that
latent space to find the rule that explains a task's worked examples, then
executes it on the held-out input. This "infer the rule, then run it" loop is
the same idea behind Yann LeCun's world-model program (a learned latent model
you can plan/search in), specialised to ARC grids and made trainable end-to-end.

The repo ships **two implementations of the same architecture**:

| | `numpy_lpn/` | `lpn/` |
|---|---|---|
| Dependencies | **NumPy only** | PyTorch |
| Purpose | CPU demo that *actually runs here* | the scalable repo you train on a GPU |
| Includes its own | reverse-mode autograd engine | uses `torch.autograd` |
| Trained in this project | yes (3k steps, CPU) | config provided; you run it |

If you just want to see it learn, run the NumPy demo — it needs nothing but
`numpy`. If you want real ARC accuracy, train `lpn/` on a GPU.

---

## How it works

A task is a few demonstration pairs `(Xᵢ, Yᵢ)` that share a hidden rule, plus a
test input whose output you must produce.

```
              ┌─────────────────────────────────────────────┐
   (Xᵢ, Yᵢ) → │ ENCODER  E(X,Y) → z      "infer the program" │ → zᵢ  (latent rule)
              └─────────────────────────────────────────────┘
                                  │   test-time search: move z to best fit demos
                                  ▼
              ┌─────────────────────────────────────────────┐
   X_test  →  │ DECODER  D(X,z) → Ŷ      "execute the program"│ → Ŷ_test
              └─────────────────────────────────────────────┘
```

* **Encoder** — a self-attention network reads one demonstration pair and emits
  a latent vector `z` (a point in "program space"). It is variational, so the
  space is smooth and searchable.
* **Decoder** — given an input grid and a latent `z`, it predicts the output
  grid. It uses *cross-attention* from each output cell to the input grid (so it
  can copy/move/reflect cells), a same-position **copy path** (so identity and
  recolouring are easy), and a head that predicts the output grid's height and
  width (ARC outputs are often a different size than the input).
* **Leave-one-out training** — infer `z` from demo *i*, then reconstruct a
  *different* demo *j*. This forces `z` to capture the transferable rule rather
  than memorising one output. A small KL term keeps the latent space smooth.
* **Test-time latent search** — for a new task, encode each demo to a candidate
  `z`, then refine the best candidates by gradient descent on how well they
  reproduce the demonstrations. Decode the test input with the winner. Searching
  (not just encoding) is what makes the LPN robust to unseen tasks.

Grids are encoded on a fixed `maxg × maxg` canvas with a `PAD` token for cells
outside the grid; attention masks ignore the padding and the loss down-weights
it so the model learns content, not background.

---

## Repository layout

```
lpn-arc/
├── numpy_lpn/            # dependency-free demo (the CPU run in this project)
│   ├── autograd.py       #   tiny reverse-mode autograd (gradient-checked)
│   ├── grids.py          #   grid <-> canvas encoding + augmentation
│   ├── synth.py          #   procedural ARC-style task generator
│   ├── model.py          #   LPN: encoder, latent, decoder, search, Adam
│   └── train_demo.py     #   trains on CPU, evaluates, writes artifacts/
├── lpn/                  # scalable PyTorch implementation (train on GPU)
│   ├── grids.py  data.py  synth.py   # synth.py = 21 ARC-style rule families
│   ├── run.py (repo root)            # single entry point: GPU train -> evaluate
│   ├── model.py          #   LPN as an nn.Module (batched attention)
│   ├── search.py         #   test-time latent search
│   ├── train.py          #   training loop (synthetic pre-train + ARC fine-tune)
│   └── evaluate.py       #   ARC pass@2 evaluation
├── configs/              # cpu_small.yaml (laptop) · gpu_base.yaml (full)
├── data/samples/         # real ARC-AGI-1 & ARC-AGI-2 tasks (bundled)
├── download_data.py      # fetch the FULL datasets (run with internet)
├── tests/test_smoke.py   # gradient checks + forward/search/train sanity
└── artifacts/            # demo outputs: weights, metrics.json, examples
```

---

## Quickstart

### 1. The NumPy demo (no install beyond NumPy)

```bash
pip install numpy
# train ~3k steps on CPU (checkpoint/resume friendly), then evaluate
python -m numpy_lpn.train_demo --budget_s 30            # repeat with --resume to train more
python -m numpy_lpn.train_demo --final --resume         # write metrics + example grids
```

Outputs land in `artifacts/` (`metrics.json`, `real_examples.txt`, weights).

### 2. The PyTorch repo (real GPU training) — one command: `run.py`

`run.py` is the single entry point. It **trains on the GPU and then evaluates**,
auto-detecting CUDA and using mixed precision. Every model and training
hyper-parameter is a CLI flag (flags override the `--config` YAML).

```bash
pip install -r requirements.txt
python download_data.py        # fetch the FULL ARC-AGI-1 & ARC-AGI-2 datasets

# Train + evaluate in one go, with fully custom model & hyper-parameters:
python run.py --mode all \
    --config configs/gpu_base.yaml \
    --train-data data/ARC-AGI-1/data/training \
    --eval-data  data/ARC-AGI-2/data/evaluation \
    --d-model 384 --latent 192 --n-enc 8 --n-dec 8 --n-heads 12 --d-ff 1024 \
    --steps 200000 --batch 48 --lr 2.5e-4 --warmup 1000 --synth-frac 0.4 \
    --search-steps 96 --restarts 6 --out checkpoints/lpn.pt
```

`run.py --help` lists every flag. Common ones:

| group | flags |
|---|---|
| model | `--maxg --d-model --latent --n-enc --n-dec --n-heads --d-ff --dropout --pad-weight --shape-weight --kl-weight` |
| training | `--steps --batch --lr --weight-decay --warmup --grad-clip --synth-frac --eval-every --seed --device --amp/--no-amp --compile` |
| evaluation | `--search-steps --search-lr --restarts --eval-limit` |
| io | `--config --train-data --eval-data --out --ckpt --mode {train,eval,all}` |

```bash
# quick laptop sanity check (pure synthetic, CPU is fine)
python run.py --mode all --config configs/cpu_small.yaml --eval-data data/samples

# evaluate an existing checkpoint only
python run.py --mode eval --ckpt checkpoints/lpn.pt --eval-data data/ARC-AGI-2/data/evaluation
```

The lower-level modules `lpn.train` and `lpn.evaluate` are still runnable on
their own. Both datasets share one JSON schema, so the same code trains and
evaluates ARC-AGI-1 and ARC-AGI-2 — just point the data flags at the split you
want.

### 3. Tests

```bash
python tests/test_smoke.py      # or: pytest -q
```

The autograd engine is checked against finite differences (rel. error ≈ 1e-9);
the PyTorch tests are skipped automatically if torch is not installed.

---

## Results (honest, from the CPU demo in this project)

The NumPy model here is deliberately tiny — **48,003 parameters, trained for
3,000 steps on a CPU** over the **21-family** generator — purely to prove the
pipeline learns end-to-end. It is trained **only on synthetic tasks**; the real
ARC samples are never seen during training. (Numbers vary run-to-run with the
random family mix; see `artifacts/metrics.json` and `artifacts/diagnostic.json`.)

* **Held-out synthetic tasks:** ~15–29% two-attempt exact-match. The richer
  family set raised this from ~21% (11 families) to ~29% on the evaluation slice.
* **What it learns:** local / global-statistic rule families — *identity,
  recolour, colour-map, swap, crop-to-content, fill* — and it predicts the
  correct output **shape ~90–100%** of the time (mean cell accuracy ≈ 0.6). It
  does **not** yet reliably capture non-local, position-dependent rules
  (reflection, rotation, tiling, per-cell shifts) at this size.
* **Real ARC-AGI-1 / ARC-AGI-2 samples:** **0 solved.** On real tasks it gets the
  output *shape* right and copies structure, but not the specific rule.

This is exactly what you'd expect from a 48k-param CPU model and is *not* a bug —
it is the motivation for the `lpn/` GPU config (millions of parameters, hundreds
of thousands of steps, real-data fine-tuning, and far more test-time search). For
context, published ARC-AGI-1 results for LPN-style latent-search models without
pretrained LLMs are roughly in the 3–10% (test) / single-digit-to-mid-tens
(train) range, and ARC-AGI-2 remains very hard across the board.

### Pushing accuracy higher

The architecture is the easy part; ARC rewards scale and search. In rough order
of impact: train the `gpu_base` config (or larger) for ≥10⁵ steps; increase
test-time search (`--search_steps`, `--restarts`); add the ARC training split
with heavier augmentation (`synth_frac` < 0.5); enrich `synth.py` with more rule
families and compositions; and add decoder self-attention / more heads.

---

## Push to GitHub

The folder ships as an initialised git repository with a first commit, so
publishing is one step. With the [GitHub CLI](https://cli.github.com):

```bash
./push_to_github.sh latent-program-network-arc public
```

Or manually — create an empty repo at https://github.com/new (no README), then:

```bash
git remote add origin https://github.com/<you>/latent-program-network-arc.git
git push -u origin main
```

## Data & attribution

`data/samples/` contains a handful of real tasks for out-of-the-box demos:
ARC-AGI-1 from [github.com/fchollet/ARC-AGI](https://github.com/fchollet/ARC-AGI)
(Apache-2.0) and ARC-AGI-2 from
[github.com/arcprize/ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2). Run
`download_data.py` for the full corpora. ARC-AGI was created by François Chollet;
ARC-AGI-2 by the ARC Prize team.

## References

* F. Chollet, *On the Measure of Intelligence* (2019) — the ARC benchmark.
* C. Bonnet & M. Macfarlane, *Searching Latent Program Spaces* (2024) — the LPN
  method this repo implements.
* Y. LeCun, *A Path Towards Autonomous Machine Intelligence* (2022) — the
  world-model / JEPA framing of "infer a latent state, then plan/search in it."
