# Tiny Transformer Romanization Trainer (Japanese, Korean, Urdu)

A character-level Tiny Transformer (~367K parameters at `D=96, L=4, H=4, HID=256`, `VOCAB=97`, `CTX=128`) trained to translate English words into canonical Latin romanizations for **Japanese (Hepburn)**, **Korean (Revised Romanization)**, and **Urdu**, with **"I don't know."** abstention, **LLM-paraphrase distillation**, and **mechanistic interpretability** (attention maps, head ablation, calibration, PCA, logit lens).

**Research question:** Does adding LLM-generated paraphrases and "I don't know" training make a 367K-parameter model more accurate and more honest, and can we see why inside the model?

## Repository Layout

```
tiny-romanizer/
  training/
    Tiny-2.1/        # Cloned Tiny-2.1 baseline repo
    my_data.py       # Dataset builder (Variants A, B, D) & fixed eval buckets
    train_hw.py      # PC PyTorch training + 8-bit .bin export + loss logging
    eval_hw.py       # 6-bucket evaluation (seen, held-out templates/words, nonsense, wrong-lang, hallucination)
    chat.py          # Interactive prompt loop
  data/
    words.csv        # 30 canonical words x 3 languages (25 train, 5 held-out)
    templates.json   # Train templates, held-out templates, paraphrases, OOD/IDK configs
  colab/
    tiny_romanizer_keras.ipynb  # Keras T4 GPU port, sanity checks, Phase 5 & Phase 6
  models/            # Saved .pt, .bin, and Keras checkpoints
  results/           # Loss CSVs, eval JSONs, plots, benchmark tables
  NOTES.md           # Command & AI-reflection log
```

## Dataset Card

- **Source of truth:** `data/words.csv` (30 words across greetings, numbers 1-10, colors, family, food, animals, common verbs; zero cross-language romanization collisions).
- **Held-out words (5):** `sorry`, `seven`, `white`, `tea`, `sleep` (never seen in training; expected answer at test time: `"I don't know."`).
- **Variants:**
  - **A (handwritten):** 450 pairs (25 train words x 3 languages x 6 train templates, including reverse lookup).
  - **B (+ paraphrases):** 1,200 pairs (A + 10 question-only paraphrase templates; answers always from `words.csv`).
  - **D (+ "I don't know."):** 1,285 pairs (B + 40 nonsense-language pairs + 45 unlisted-word pairs).

## Quickstart Commands

### 1. Validate Dataset
```bash
python3 training/my_data.py
```

### 2. Phase 1: Tiny-2.1 Baseline (PC)
```bash
cd training/Tiny-2.1/training
python3 train2.py bench
python3 train2.py train 3 ../../../models/local_3m.pt
python3 train2.py eval ../../../models/local_3m.pt 15
python3 train2.py export ../../../models/local_3m.pt ../../../models/local_3m.bin
```

### 3. Phase 3: Train on Romanization Dataset (PC)
```bash
python3 training/train_hw.py --variant A --cfg 64,3,4,128 --minutes 5 \
  --out models/my_pc_model.pt --export models/my_pc_tiny.bin
python3 training/eval_hw.py models/my_pc_model.pt --json results/eval_pc_A.json
python3 training/chat.py models/my_pc_model.pt
```

### 4. Phase 4-6: Colab T4 GPU (Keras)
Upload or open `colab/tiny_romanizer_keras.ipynb` in Google Colab with a **T4 GPU** runtime and run all cells.

## Results Summary

### Tiny-2.1 Baseline Chat
![Baseline chat screenshot](results/baseline_chat.png)

### PC Romanizer Output & Loss Curve (Variant A)
![PC model output screenshot](results/mymodel_output.png)
![PC training loss curve](results/pc_train_loss.png)

*(Fill in after running PC baseline, Colab Keras port, Phase 5 architecture sweep, and Phase 6 A/B/D comparison.)*

| Model / Variant | Config | Params | Seen % | Held-out Tmpl % | Held-out Word % | Nonsense % | Wrong-Lang % | Hallucination % |
|---|---|---|---|---|---|---|---|---|
| PC Baseline (A) | D=64, L=3, H=4, HID=128 | 113,152 | 100.0% | 11.7% | 0.0% | 0.0% | 1.9% | 100.0% |
| Colab Keras (A) | D=96, L=4, H=4, HID=256 | 366,528 | 100.0% | 10.0% | 0.0% | 0.0% | 3.8% | 100.0% |

### PC CPU vs. Colab T4 GPU Benchmark (`D=96, L=4, H=4, HID=256`, `366,528` params)

| Device | Speed (`s/step`) | Throughput (`steps/s`) | 3-Min Steps (Variant A) | Final Loss |
|---|---|---|---|---|
| PC CPU (PyTorch) | `0.246 s/step` | `4.1 steps/s` | — | — |
| Colab T4 GPU (Keras) | `0.0175 s/step` | `57.2 steps/s` | `10,300` | `0.000` |

**Keras Porting Lesson:** Using `@tf.function(input_signature=(tf.TensorSpec([None, None], tf.int32), tf.TensorSpec([None, None], tf.float32)))` prevented TensorFlow from retracing on every variable-length batch, and PyTorch `nn.Linear` weights `(out, in)` must be transposed (`.T`) when copying into Keras `Dense` layers `(in, out)` (achieving `1.53e-05` max logit difference).

### Part 4: Architecture & Hyperparameter Experiments (Colab T4, Variant A, 1-Min Budget)

![Architecture Experiments](results/arch_experiments.png)

| Group | Config | Params | Steps | Speed (`s/step`) | Final Loss | Seen % | Held-out Tmpl % | Wrong-Lang % | Float32 / 8-bit Size |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Depth | `L=1` (`D=96, H=4, HID=256`) | 107,904 | 7,655 | 0.0079 | 0.0 | 100.0% | 8.3% | 3.8% | 421.5 KB / 110.0 KB |
| Depth | `L=4` (`D=96, H=4, HID=256`) | 366,528 | 3,098 | 0.0196 | 0.0 | 100.0% | 6.7% | 3.8% | 1431.8 KB / 372.9 KB |
| Depth | `L=6` (`D=96, H=4, HID=256`) | 538,944 | 2,253 | 0.0272 | 0.0 | 100.0% | 10.0% | 1.0% | 2105.2 KB / 548.1 KB |
| Width | `64/128` (`L=4, H=4`) | 146,048 | 3,324 | 0.0183 | 0.0 | 100.0% | 3.3% | 1.0% | 570.5 KB / 152.2 KB |
| Width | `96/256` (`L=4, H=4`) | 366,528 | 3,139 | 0.0194 | 0.0 | 100.0% | 8.3% | 2.9% | 1431.8 KB / 372.9 KB |
| Width | `128/384` (`L=4, H=4`) | 685,312 | 2,940 | 0.0208 | 0.0 | 100.0% | 8.3% | 2.9% | 2677.0 KB / 689.5 KB |
| Heads | `H=1` (`D=96, L=4, HID=256`) | 366,528 | 3,227 | 0.0189 | 0.0 | 100.0% | 15.0% | 2.9% | 1431.8 KB / 372.9 KB |
| Heads | `H=4` (`D=96, L=4, HID=256`) | 366,528 | 3,223 | 0.0189 | 0.0 | 100.0% | 11.7% | 3.8% | 1431.8 KB / 372.9 KB |
| Heads | `H=8` (`D=96, L=4, HID=256`) | 366,528 | 2,979 | 0.0204 | 0.0 | 100.0% | 11.7% | 1.9% | 1431.8 KB / 372.9 KB |

#### Training Dynamics & Ablations (`D=96, L=4, H=4, HID=256`, 1-Min Budget)

| Experiment | Steps | `steps/s` | Approx `tok/s` | Final Loss | Seen % | Held-out Tmpl % |
|---|---:|---:|---:|---:|---:|---:|
| `bs=32` | 3,269 | 53.4 | 68,349 | 0.0 | 100.0% | 15.0% |
| `bs=256` | 1,435 | 23.5 | 240,243 | 0.0 | 100.0% | 10.0% |
| `GELU` | 3,056 | 50.1 | 128,227 | 0.0 | 100.0% | 8.3% |
| `no_pos` | 3,307 | 54.4 | 139,232 | 0.0 | 100.0% | 13.3% |
| `no_norm` | 4,098 | 67.4 | 172,625 | 0.0 | 100.0% | **0.0%** |

#### Accuracy, Speed, and Size Tradeoff Analysis
Across all 9 controlled runs on Variant A (450 training pairs), every configuration reached `100.0%` on seen questions and `0.0` training loss within 1 minute on the T4 GPU, but **memorization vs. generalization** remained the main bottleneck (`3.3%–15.0%` on held-out templates) because Variant A only exposes 6 training templates. Increasing width from `64/128` (`146K` params, `3.3%` held-out) to `96/256` (`367K` params, `8.3%` held-out) improved paraphrase generalization without hurting speed (`0.0183` vs. `0.0194 s/step`), whereas scaling further to `128/384` (`685K` params, `689.5 KB` 8-bit) nearly doubled model size with no held-out gain (`8.3%`). Varying depth (`L=1, 4, 6`) showed that `L=1` is `2.5×` faster (`0.0079 s/step`) and only `110.0 KB` quantized, while `L=6` reduced wrong-language errors to `1.0%` at `548.1 KB`. Overall, **`D=96, L=4, H=4, HID=256`** (`366,528` params, `372.9 KB` 8-bit, `~0.019 s/step`)—or `H=1`/`H=8` depending on whether paraphrase accuracy (`15.0%`) or low wrong-language rate (`1.9%`) is prioritized—offers the best balance of capacity, speed, and compact 8-bit footprint.

In the training-dynamics and ablation checks, increasing batch size from `bs=32` to `bs=256` reduced `steps/s` from `53.4` to `23.5` as Python CPU batch generation (`make_batch`) and larger matmuls took more time per step, yet GPU parallelism still increased token throughput `3.5×` (`68.3K` → `240.2K tok/s`). Removing `RMSNorm` (`no_norm`) sped up each step (`0.0146 s/step`) but slowed early convergence (`1.364` loss at step 200 vs. `0.265` with `RMSNorm`) and collapsed held-out template accuracy to `0.0%`, confirming that normalization is critical for stable generalization even at 367K parameters.

## AI Reflection

I used an AI coding assistant (Antigravity / Gemini) to scaffold the dataset generator (`my_data.py`), evaluation harness (`eval_hw.py`), and the Keras/TensorFlow port (`tiny_romanizer_keras.ipynb`), which accelerated translating PyTorch modules (`RMSNorm`, causal attention, weight-tied logits) and debugging environment issues such as `torch==2.2.2` compatibility with Python 3.9 vs. 3.13 on Intel macOS. Two concrete issues I caught and fixed during execution were: (1) an initial hardcoded `/content/tiny-romanizer` path in the Colab notebook that failed when the project lived in a Google Drive subfolder (`MyDrive/Colab Notebooks/tiny-romanizer`), which we fixed with dynamic path discovery; and (2) the 2-minute-per-run sweep timing out mid-loop in Colab, which we fixed by reducing the budget to 1 minute per run and writing `arch_experiments.csv` incrementally after each configuration.
