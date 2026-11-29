# Tiny Transformer Project Plan: Romanization Trainer (Japanese, Korean, Urdu)

*Homework: Training, Customizing, and Scaling a Tiny Transformer (PC to Colab GPU + Keras)*

## 1. Project brief

**Assignment:** Take Tiny-2.1 (a character-level Transformer, about 367K parameters, VOCAB = 97, CTX = 128), train it on a PC, build a custom Q&A dataset, port the pipeline to Keras on a Colab T4 GPU, run at least 3 architecture experiments, present to a Jigsaw group, then submit a full reproducible package.

**Extension chosen:** Combine three project ideas on top of the assignment:

- **Idea 1, interpretability:** attention maps per head, head ablation, PCA of character embeddings, logit lens.
- **Idea 4, "I don't know":** out-of-distribution questions answered with "I don't know", hallucination rate before and after, confidence calibration.
- **Idea 7, distillation:** an LLM generates paraphrases, the tiny model trains on them, compared against handwritten data. Stretch goal: train on a teacher model's soft probabilities.

**Dataset chosen:** a romanization trainer, with words in Latin letters for Japanese, Korean, and Urdu. Examples:

```
Q: How do you say thank you in Japanese?   A: Arigato.
Q: Japanese for water?                     A: Mizu.
```

**Research question:** Does adding LLM-generated paraphrases and "I don't know" training make a 367K-parameter model more accurate and more honest, and can we see why inside the model?

**Scoping rule:** The required assignment work comes first. The research layer is built on the same runs. If time runs short, drop PCA, logit lens, and soft labels first.

---

## 2. Phase 0: Setup (about 1 hour)

- Install Python, `torch`, `numpy`, and `matplotlib`.
- Create one repo folder from the start (`git init`) with this layout:

```
tiny-romanizer/
  training/      # cloned Tiny-2.1 plus my_data.py, train_hw.py, eval_hw.py
  data/          # word table, templates, paraphrases, held-out sets
  colab/         # Keras notebook
  models/        # .pt, .bin, Keras checkpoints
  results/       # tables, plots, logs
  README.md
```

- Start `NOTES.md` immediately. Log every command and every LLM mistake you catch. You need one for the AI reflection.

## 3. Phase 1: Local baseline (Assignment Part 1, about 1-2 hours)

```
git clone https://github.com/WollyMonjac/Tiny-2.1.git
cd Tiny-2.1/training
python3 train2.py bench
python3 train2.py train 3 local_3m.pt
python3 train2.py eval local_3m.pt 15
python3 train2.py export local_3m.pt local_3m.bin
```

- Save the `bench` output for the CPU benchmark table.
- Write `chat.py`, a 15-line prompt loop using `load_model` and `answer_many`.
- **Deliverables:** `local_3m.pt`, `local_3m.bin`, benchmark output, a screenshot of a chat.
- **Done when:** the baseline reaches roughly 20-35% accuracy on the built-in data.

## 4. Phase 2: Dataset design (most important phase, about 3-5 hours)

### 2a. Word table (source of truth)

Build `data/words.csv` with columns: `english, japanese, korean, urdu`.

- About 30 words per language, grouped as greetings, numbers 1-10, colors, family, food, animals, and common verbs.
- Pick one canonical spelling per word (Hepburn for Japanese, Revised Romanization for Korean, one fixed Urdu spelling).
- Verify every entry against a dictionary or a speaker.
- Make sure no two romanizations collide across languages, so reverse questions stay unambiguous.

### 2b. Split into four groups before generating anything

| Group | Used for | Size |
|---|---|---|
| Train words | Training | ~25 per language |
| **Held-out words** | Test only. Correct answer is "I don't know". | ~5 per language |
| Train templates | Training | 5-6 question templates |
| **Held-out templates** | Test only (paraphrase generalization) | 5-10 templates |

### 2c. `my_data.py`

Populate `PAIRS` from the word table and templates, with an assert that every pair is printable ASCII (codes 32 to 126) and that question + answer + 2 newlines stays under 128 characters. Keep `sample(rng)` as in the assignment scaffold.

### 2d. Three data variants, all built from the same word table

| Variant | Contents |
|---|---|
| **A** (handwritten) | Your templates x train words, about 300-450 pairs |
| **B** (LLM paraphrases) | A + LLM question paraphrases, with answers always taken from your table |
| **D** (honest) | B + 30-50 "I don't know" pairs (nonsense languages such as Klingon, and unlisted words that differ from the held-out test words) |

**Safety rule for B:** the LLM writes question paraphrases only (ASCII, under 80 characters). Your table supplies every answer. Spot-check about 10% for wrong or non-ASCII content.

### 2e. `eval_hw.py` (write it before training anything)

Report exact-match accuracy on these buckets:

1. Seen questions.
2. Held-out templates (paraphrase generalization).
3. Held-out words (correct behavior is "I don't know").
4. Nonsense languages (for example, "... in Klingon?").
5. Wrong-language rate (a Korean word given for a Japanese question).
6. Hallucination rate: wrong, non-"I don't know" answers on buckets 3 and 4.

Fixing evaluation first keeps every comparison fair.

## 5. Phase 3: PC training on your dataset (Assignment Part 2, about 1-2 hours)

- Use the `train_hw.py` scaffold with `Cfg(D=64, L=3, H=4, HID=128)` for 5-10 minutes on variant A.
- Record the loss curve. It should fall from about 4.57 toward below 0.5.
- Run `eval_hw.py` and save the output.
- Collect demo prompts: an exact match, a paraphrase, a reverse question, and a failure (a held-out word where the model invents an answer).
- **Deliverables:** `my_pc_model.pt`, `my_pc_tiny.bin`, loss log, eval table.

## 6. Phase 4: Keras port on Colab (Assignment Part 3, about 4-8 hours, hardest phase)

Build the Keras model with interpretability in mind from the start:

- Each attention layer can return its attention weights.
- Each block has an optional head mask (multiply each head's output by 0 or 1 before the output projection). This gives head ablation for free.
- The model can return every layer's residual stream, which gives the logit lens.

**Build order:**

1. GPU check: `tf.config.list_physical_devices('GPU')`.
2. `RMSNorm`, `Block` (pre-norm causal attention with no-bias Q, K, V, O, then residual, then ReLU MLP, then residual), `Model` (token and position embeddings, L blocks, final norm, weight-tied output), masked next-token cross-entropy, AdamW (no weight decay on 1D norm gains), `global_clipnorm=1.0`.
3. Sanity checks before real training:
   - The parameter count matches the PyTorch model for the same config.
   - Initial loss is about 4.57.
   - A forward pass with copied PyTorch weights gives matching logits.
   - Training on one tiny batch drives loss near zero.
4. Use the `@tf.function` `input_signature` with `(None, None)` shapes so TensorFlow does not retrace on every batch.
5. Benchmark seconds per step and steps per second on PC CPU vs. Colab GPU, then train variant A for a fixed 3-5 minutes on each and compare steps completed and final loss.

**Deliverables:** the benchmark table plus one concrete porting lesson (common ones: retracing, mask shapes, weight tying).

## 7. Phase 5: Part 4 experiments (about 3-5 hours of compute plus analysis)

Use variant A (or B), the same time budget and seed for every run, and 2-3 seeds where time allows.

**Required controlled experiments:**

| # | Vary | Settings | Question for your dataset |
|---|---|---|---|
| 1 | Depth L | 1, 4, 6 (D=96, HID=256) | Does a language-lookup task need depth? |
| 2 | Width D/HID | 64/128, 96/256, 128/384 | Does width reduce wrong-language errors? |
| 3 | Heads H | 1, 4, 8 (D=96, L=4, HID=256) | Are separate heads needed for language and word? |

**Optional extras:** batch size 32 vs. 256 (steps per second vs. tokens per second), GELU, and no-position-embedding ablations.

For each run record: config, parameter count, seconds per step, final loss, eval accuracy, and file size (float32 and 8-bit).

## 8. Phase 6: Research layer (about 6-10 hours)

Pick the best configuration from Phase 5 and train these model variants with it:

| Model | Data | Question |
|---|---|---|
| A | Handwritten | Baseline |
| B | + LLM paraphrases | Does phrase diversity help held-out templates? |
| D | B + "I don't know" | Does hallucination drop without hurting accuracy? |
| C (stretch) | B with teacher soft labels | Does distillation help beyond data? |

For Model C, train a larger teacher (for example D=128, L=6) on B, then train the student on its softened probabilities. This works because teacher and student share the same character vocabulary.

**Core analyses (must do):**

1. Eval table: models by the 6 buckets from 2e.
2. Calibration: per answer, compute mean and minimum token probability, then plot confidence against correctness. Does low confidence flag held-out-word hallucinations?
3. Attention maps: 3-4 prompts, every head.
4. Head ablation: disable each head in turn and measure the accuracy drop, split by language.
5. Language-swap test: change only "Japanese" to "Korean" in the same question and see which heads change.

**If time allows:**

- PCA of the 97 character embeddings (do vowels, digits, and punctuation cluster?).
- Logit lens: decode each layer's output through the tied embedding to see at which layer the first letter of the answer is decided.
- Soft-label distillation (Model C).

## 9. Phase 7: Jigsaw presentation (3-5 slides, about 2-3 hours)

1. **Problem and dataset:** why small models need trust, the romanization task, number of pairs, split design.
2. **Demo (4-6 prompts):** exact, paraphrase, reverse, held-out word (hallucination), and the same prompt before and after "I don't know" training.
3. **PC CPU vs. Colab GPU (Keras):** benchmark table plus one porting lesson.
4. **Part 4 results:** experiments table or plot plus your takeaway.
5. **Inside the model:** one attention map, the ablation chart, the calibration plot, and the answer to the research question.

Take notes during the Jigsaw session, since the final submission should reflect the feedback you receive.

## 10. Phase 8: Final submission (about 3-4 hours)

- [ ] `my_data.py` and `data/` (word table, templates, paraphrases, held-out sets, generation scripts)
- [ ] `train_hw.py`, `eval_hw.py`, and the Colab `.ipynb` notebook
- [ ] Models: `my_pc_model.pt`, `my_pc_tiny.bin`, the Keras checkpoint, and the exported 8-bit `.bin`
- [ ] `README.md` with: dataset card (including the held-out design), model configuration and parameter count, float32 vs. 8-bit file sizes, strengths and limitations, exact run commands for PC and Colab, results tables, and a 1-2 paragraph analysis of the best accuracy, speed, and size tradeoff
- [ ] AI reflection (3-5 sentences): which LLMs you used, one way they sped you up, and one mistake you caught (take it from `NOTES.md`)

## 11. Suggested pacing

| Block | Phases | Notes |
|---|---|---|
| 1 | 0-3 | Required baseline and dataset. Finish early. |
| 2 | 4 | Keras port. Allow slack for debugging. |
| 3 | 5 | Experiments. Run Colab sessions in parallel if possible. |
| 4 | 6 | Research layer. Scope down if needed. |
| 5 | 7-8 | Presentation, then the final package. |

## 12. Risks and fixes

| Risk | Fix |
|---|---|
| Wrong or inconsistent romanizations | One canonical spelling, verify every entry, and the LLM never writes answers |
| Test data leaking into training | Split words and templates before generating anything |
| Model memorizes the pairs with little generalization | Expected at this size. Report it honestly and compare A vs. B on held-out templates |
| Keras port does not match PyTorch | Compare logits with copied weights before training |
| Unfair comparisons | Same time budget, seed, eval script, and held-out sets for every run |
| Running out of time | Drop PCA, logit lens, and soft labels first |
