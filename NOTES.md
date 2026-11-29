# Project Notes & AI Reflection Log

Log every command you run, benchmark numbers, observations, and every LLM mistake you catch here (for the Phase 8 AI reflection).

## 1. Environment & Setup Log

- Repo initialized at `tiny-romanizer/` with `Tiny-2.1` cloned into `training/Tiny-2.1`.
- Dataset validated: Variant A (450 pairs), Variant B (1,200 pairs), Variant D (1,285 pairs), zero romanization collisions.

## 2. Commands Run

- `python3 training/my_data.py` -> verified pair counts and eval buckets.
- `python3 training/train_hw.py --variant A --cfg 64,3,4,128 --minutes 5` -> 8,456 steps, loss 4.733 -> 0.000, exported `models/my_pc_tiny.bin` (120,784 bytes).
- `python3 training/eval_hw.py models/my_pc_model.pt --show 10 --json results/eval_pc_A.json` -> Seen 100.0%, Held-out templates 11.7%, Held-out words 0.0%, Nonsense 0.0%, Wrong-lang 1.9%, Hallucination 100.0%.
- Colab T4 GPU (`TF 2.21.0`): `D=96, L=4, H=4, HID=256` (`366,528` params) -> PyTorch weight-copy max logit diff `1.53e-05`; 3-min Variant A: `10,300` steps (`0.0175 s/step`, `14.1x` faster than PC CPU `0.246 s/step`), final loss `0.000`, eval `100.0%` seen / `10.0%` held-out tmpl / `3.8%` wrong-lang / `100.0%` hallucination.
- Porting lesson: `@tf.function(input_signature=(None, None))` avoids retracing on variable-length batches, and PyTorch `Linear` weights `(out, in)` must be transposed `.T` for Keras `Dense` `(in, out)`.

## 3. LLM Mistakes Caught (for AI Reflection)

- *(Add any mistakes you catch while reviewing generated paraphrases, romanizations, or Colab code.)*
