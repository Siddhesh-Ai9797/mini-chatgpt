"""
Learning exercise, do this before train_tokenizer.py.
Write byte pair encoding yourself in plain Python, following Karpathy's
"Let's build the GPT Tokenizer" video. Too slow for the real run, perfect for understanding.

Test on data/sample.txt with vocab_size = 512.
"""


def get_pair_counts(ids):
    # TODO 1: count every neighbor pair, return dict {(a, b): count}
    raise NotImplementedError


def merge(ids, pair, new_id):
    # TODO 2: replace every pair (a, b) in ids with new_id
    raise NotImplementedError


class BasicBPE:
    def train(self, text, vocab_size):
        # TODO 3: ids = list(text.encode("utf-8"))
        #   for i in range(vocab_size - 256): find top pair, merge, save in self.merges
        #   build self.vocab {id: bytes}
        raise NotImplementedError

    def encode(self, text):
        # TODO 4: apply merges in the order they were learned
        raise NotImplementedError

    def decode(self, ids):
        # TODO 5: join bytes, decode utf-8 with errors="replace"
        raise NotImplementedError


if __name__ == "__main__":
    # Check: decode(encode(text)) == text for any text.
    pass
