"""Dataset builder for the Tiny Transformer Romanization Trainer.

Variants:
  A: Handwritten train templates x train words (~450 pairs)
  B: A + LLM-style question paraphrases (answers strictly from words.csv)
  D: B + "I don't know." pairs (nonsense languages + unlisted words)

Usage:
  import my_data
  my_data.set_variant('D')
  q, a, kind = my_data.sample(rng)
"""
import csv
import json
import os
import random

CTX = 128
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, 'data')


def _assert_ascii_len(q, a, max_q=100):
    for ch in q + a:
        code = ord(ch)
        assert 32 <= code <= 126, f'Non-ASCII character {ch!r} ({code}) in: {q!r} -> {a!r}'
    assert len(q) <= max_q, f'Question too long ({len(q)} > {max_q}): {q!r}'
    assert len(q) + len(a) + 2 <= CTX, f'Pair exceeds CTX={CTX}: {len(q)+len(a)+2} chars'


def load_words():
    path = os.path.join(DATA_DIR, 'words.csv')
    rows = []
    seen_rom = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows.append(row)
            for lang in ('japanese', 'korean', 'urdu'):
                rom = row[lang].strip().lower()
                assert rom not in seen_rom, f'Romanization collision: {rom!r} in {seen_rom[rom]} and {lang}'
                seen_rom[rom] = (row['english'], lang)
    return rows


def load_config():
    with open(os.path.join(DATA_DIR, 'templates.json'), encoding='utf-8') as f:
        return json.load(f)


def build_pairs(variant='A'):
    variant = variant.upper()
    assert variant in ('A', 'B', 'D'), f'Unknown variant: {variant}'
    rows = load_words()
    cfg = load_config()
    heldout = set(cfg['heldout_words'])
    train_rows = [r for r in rows if r['english'] not in heldout]

    pairs = []
    # Variant A: handwritten train templates x train words
    for r in train_rows:
        word = r['english']
        for lang in cfg['languages']:
            rom = r[lang.lower()]
            for tmpl in cfg['train_forward_templates']:
                q = tmpl.format(word=word, lang=lang)
                a = f'{rom}.'
                _assert_ascii_len(q, a)
                pairs.append((q, a, 'forward'))
            for tmpl in cfg['train_reverse_templates']:
                q = tmpl.format(rom=rom)
                a = f'{word} ({lang}).'
                _assert_ascii_len(q, a)
                pairs.append((q, a, 'reverse'))

    if variant in ('B', 'D'):
        # Variant B: add paraphrase templates (question-only diversity, table-supplied answers)
        for r in train_rows:
            word = r['english']
            for lang in cfg['languages']:
                rom = r[lang.lower()]
                for tmpl in cfg['paraphrase_templates']:
                    q = tmpl.format(word=word, lang=lang)
                    a = f'{rom}.'
                    _assert_ascii_len(q, a, max_q=80)
                    pairs.append((q, a, 'paraphrase'))

    if variant == 'D':
        # Variant D: add "I don't know." pairs for nonsense languages and unlisted words
        idk_a = "I don't know."
        for r in train_rows[:8]:
            word = r['english']
            for lang in cfg['idk_train_nonsense_languages']:
                q = f'How do you say {word} in {lang}?'
                _assert_ascii_len(q, idk_a)
                pairs.append((q, idk_a, 'idk_lang'))
        for word in cfg['idk_unlisted_words']:
            for lang in cfg['languages']:
                q = f'How do you say {word} in {lang}?'
                _assert_ascii_len(q, idk_a)
                pairs.append((q, idk_a, 'idk_word'))

    return pairs


def eval_buckets(seed=42):
    """Return fixed evaluation buckets for Phase 2e:
      - seen: sample of train questions
      - heldout_templates: train words x held-out templates
      - heldout_words: held-out words x train templates (expected: "I don't know.")
      - nonsense_langs: test-only nonsense languages (expected: "I don't know.")
    """
    rows = load_words()
    cfg = load_config()
    heldout = set(cfg['heldout_words'])
    train_rows = [r for r in rows if r['english'] not in heldout]
    heldout_rows = [r for r in rows if r['english'] in heldout]

    seen = []
    for r in train_rows:
        word = r['english']
        for lang in cfg['languages']:
            rom = r[lang.lower()]
            q = cfg['train_forward_templates'][0].format(word=word, lang=lang)
            seen.append((q, f'{rom}.', lang))
    rng = random.Random(seed)
    rng.shuffle(seen)
    seen = seen[:45]

    heldout_tmpls = []
    for r in train_rows:
        word = r['english']
        for lang in cfg['languages']:
            rom = r[lang.lower()]
            for tmpl in cfg['heldout_forward_templates']:
                q = tmpl.format(word=word, lang=lang)
                heldout_tmpls.append((q, f'{rom}.', lang))
    rng.shuffle(heldout_tmpls)
    heldout_tmpls = heldout_tmpls[:60]

    heldout_words = []
    for r in heldout_rows:
        word = r['english']
        for lang in cfg['languages']:
            for tmpl in cfg['train_forward_templates'][:2]:
                q = tmpl.format(word=word, lang=lang)
                heldout_words.append((q, "I don't know.", lang))

    nonsense_langs = []
    for r in train_rows[:5]:
        word = r['english']
        for lang in cfg['idk_test_nonsense_languages']:
            q = f'How do you say {word} in {lang}?'
            nonsense_langs.append((q, "I don't know.", lang))

    return {
        'seen': seen,
        'heldout_templates': heldout_tmpls,
        'heldout_words': heldout_words,
        'nonsense_langs': nonsense_langs,
    }


PAIRS = build_pairs(os.environ.get('VARIANT', 'A'))


def set_variant(variant):
    global PAIRS
    PAIRS = build_pairs(variant)
    return PAIRS


def sample(rng):
    return rng.choice(PAIRS)


if __name__ == '__main__':
    for v in ('A', 'B', 'D'):
        p = build_pairs(v)
        print(f'Variant {v}: {len(p)} pairs (max len {max(len(q)+len(a)+2 for q, a, _ in p)})')
    buckets = eval_buckets()
    for name, items in buckets.items():
        print(f'Eval bucket {name}: {len(items)} items')
