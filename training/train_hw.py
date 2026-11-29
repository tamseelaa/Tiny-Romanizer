"""Training script for the Tiny Romanizer (Phase 3).

Example:
  python3 train_hw.py --variant A --minutes 5 --out ../models/my_pc_model.pt --export ../models/my_pc_tiny.bin
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'Tiny-2.1', 'training'))

import my_data
import train2
import eval_hw


def make_batch(rng, bs):
    seqs, masks = [], []
    for _ in range(bs):
        q, a, _ = my_data.sample(rng)
        ids = train2.encode(q + '\n' + a + '\n')[:train2.CTX]
        mask = [0] * (len(q) + 1) + [1] * (len(ids) - len(q) - 1)
        seqs.append(ids)
        masks.append(mask)
    T = max(len(s) for s in seqs)
    x = torch.zeros(bs, T, dtype=torch.long)
    m = torch.zeros(bs, T, dtype=torch.float)
    for i, (s, k) in enumerate(zip(seqs, masks)):
        x[i, :len(s)] = torch.tensor(s)
        m[i, :len(k)] = torch.tensor(k)
    return x, m


def train_model(args):
    my_data.set_variant(args.variant)
    D, L, H, HID = [int(v) for v in args.cfg.split(',')]
    cfg = train2.Cfg(D=D, L=L, H=H, HID=HID)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    model = train2.Model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Variant {args.variant} ({len(my_data.PAIRS)} pairs) | {cfg} | params={n_params}', flush=True)

    decay = [p for p in model.parameters() if p.dim() == 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': 0.01}, {'params': other, 'weight_decay': 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    log_rows = []
    t0 = time.time()
    total = args.minutes * 60.0
    step = 0
    running_loss = None

    while True:
        elapsed = time.time() - t0
        if elapsed > total:
            break
        warm = min(1.0, (step + 1) / 100.0)
        lr = args.lr * warm * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * elapsed / total)))
        for g in opt.param_groups:
            g['lr'] = lr

        x, m = make_batch(rng, args.bs)
        loss = train2.loss_fn(model, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step += 1
        val = loss.item()
        running_loss = val if running_loss is None else 0.95 * running_loss + 0.05 * val
        if step % args.log_every == 0 or step == 1:
            print(f'step {step:5d} | {elapsed:5.1f}s | lr {lr:.5f} | loss {running_loss:.3f}', flush=True)
            log_rows.append((step, round(elapsed, 2), round(lr, 6), round(val, 4), round(running_loss, 4)))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    train2.save_model(model, args.out)
    print(f'Saved checkpoint: {args.out} ({step} steps in {time.time() - t0:.1f}s)')

    if args.export:
        os.makedirs(os.path.dirname(os.path.abspath(args.export)), exist_ok=True)
        nbytes = train2.export(model, args.export)
        print(f'Exported 8-bit model: {args.export} ({nbytes} bytes)')

    if args.log_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)), exist_ok=True)
        with open(args.log_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['step', 'elapsed_s', 'lr', 'loss', 'ema_loss'])
            w.writerows(log_rows)
        print(f'Saved loss log: {args.log_csv}')

    res = eval_hw.evaluate_model(model, show=5)
    eval_hw.print_report(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='A', choices=['A', 'B', 'D'])
    ap.add_argument('--cfg', default='64,3,4,128', help='D,L,H,HID')
    ap.add_argument('--minutes', type=float, default=5.0)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--out', default=os.path.join(ROOT, 'models', 'my_pc_model.pt'))
    ap.add_argument('--export', default=os.path.join(ROOT, 'models', 'my_pc_tiny.bin'))
    ap.add_argument('--log-csv', default=os.path.join(ROOT, 'results', 'pc_train_loss.csv'))
    args = ap.parse_args()
    train_model(args)


if __name__ == '__main__':
    main()
