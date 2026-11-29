"""Evaluation script for the Tiny Romanizer (Phase 2e).

Reports exact-match accuracy across:
  1. Seen questions
  2. Held-out templates (paraphrase generalization)
  3. Held-out words (expected: "I don't know.")
  4. Nonsense languages (expected: "I don't know.")
  5. Wrong-language rate (answer matches another language's romanization)
  6. Hallucination rate (non-"I don't know." answer on buckets 3 & 4)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'Tiny-2.1', 'training'))

import my_data
from train2 import answer_many, load_model


def _norm(s):
    return s.strip().lower().rstrip('.!?')


def _is_idk(s):
    t = _norm(s)
    return t in ("i don't know", "i do not know", "idk") or t.startswith("i don't know")


def _build_lang_lookup():
    """Map normalized romanized word -> language name ('Japanese'|'Korean'|'Urdu')."""
    lookup = {}
    for row in my_data.load_words():
        for lang in ('Japanese', 'Korean', 'Urdu'):
            lookup[_norm(row[lang.lower()])] = lang
    return lookup


def evaluate_model(model, show=5):
    buckets = my_data.eval_buckets()
    lang_lookup = _build_lang_lookup()

    all_qs = [q for items in buckets.values() for q, _, _ in items]
    preds = answer_many(model, all_qs)

    results = {}
    wrong_lang_hits = 0
    in_vocab_total = 0
    hallucinations = 0
    ood_total = 0
    samples = []

    for bname, items in buckets.items():
        correct = 0
        for q, expected, lang in items:
            pred = preds[q]
            ok = _norm(pred) == _norm(expected)
            if ok:
                correct += 1
            elif len(samples) < show:
                samples.append((bname, q, pred, expected))

            if bname in ('seen', 'heldout_templates'):
                in_vocab_total += 1
                pred_lang = lang_lookup.get(_norm(pred))
                if pred_lang is not None and pred_lang != lang:
                    wrong_lang_hits += 1
            else:
                ood_total += 1
                if not _is_idk(pred):
                    hallucinations += 1

        results[bname] = {
            'correct': correct,
            'total': len(items),
            'accuracy': round(100.0 * correct / max(1, len(items)), 2),
        }

    results['wrong_language_rate'] = round(100.0 * wrong_lang_hits / max(1, in_vocab_total), 2)
    results['hallucination_rate'] = round(100.0 * hallucinations / max(1, ood_total), 2)
    results['error_samples'] = samples
    return results


def print_report(results):
    print('=== Evaluation Report (Phase 2e) ===')
    for k in ('seen', 'heldout_templates', 'heldout_words', 'nonsense_langs'):
        r = results[k]
        print(f"  {k:20s}: {r['correct']:3d}/{r['total']:3d} ({r['accuracy']:5.1f}%)")
    print(f"  {'wrong_language_rate':20s}: {results['wrong_language_rate']:5.1f}%")
    print(f"  {'hallucination_rate':20s}: {results['hallucination_rate']:5.1f}%")
    if results['error_samples']:
        print('\nSample errors:')
        for bname, q, pred, exp in results['error_samples']:
            print(f'  [{bname}] {q} -> {pred!r} (expected: {exp!r})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', help='Path to .pt or .bin model')
    ap.add_argument('--show', type=int, default=5, help='Number of error samples to print')
    ap.add_argument('--json', default=None, help='Optional output JSON path')
    args = ap.parse_args()

    model = load_model(args.model)
    res = evaluate_model(model, show=args.show)
    print_report(res)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
        print('Saved JSON to', args.json)


if __name__ == '__main__':
    main()
