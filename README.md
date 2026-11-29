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
| Colab Keras (B) | D=96, L=4, H=4, HID=256 | ~367K | - | - | - | - | - | - |
| Colab Keras (D) | D=96, L=4, H=4, HID=256 | ~367K | - | - | - | - | - | - |

## AI Reflection

*(3-5 sentences from `NOTES.md`: which LLMs were used, how they sped up work, and one concrete mistake caught.)*
