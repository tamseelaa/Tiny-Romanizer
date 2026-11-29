"""Interactive chat loop using Tiny-2.1 load_model and answer_many."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'Tiny-2.1', 'training'))
from train2 import load_model, answer_many


def main():
    if len(sys.argv) < 2:
        print('Usage: python3 chat.py <model.pt|model.bin>')
        sys.exit(1)
    model = load_model(sys.argv[1])
    print('Loaded', sys.argv[1], '- type a question (Ctrl-C or empty line to quit).')
    while True:
        try:
            q = input('Q: ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            break
        print('A:', answer_many(model, [q])[q])


if __name__ == '__main__':
    main()
