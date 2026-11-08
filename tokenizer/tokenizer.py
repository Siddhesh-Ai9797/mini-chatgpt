"""
Wrapper used by every other file. Loads tokenizer.json and knows the chat format.
Test: python -m tokenizer.tokenizer
"""
import os
from tokenizers import Tokenizer


class ChatTokenizer:
    def __init__(self, path="artifacts/tokenizer/tokenizer.json"):
        self.tok = Tokenizer.from_file(path)
        self.vocab_size = self.tok.get_vocab_size()

        get = self.tok.token_to_id
        self.bos_id = get("<|bos|>")
        self.user_start = get("<|user_start|>")
        self.user_end = get("<|user_end|>")
        self.assistant_start = get("<|assistant_start|>")
        self.assistant_end = get("<|assistant_end|>")
        self.pad_id = get("<|pad|>")

    def encode(self, text, prepend_bos=False):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return [self.bos_id] + ids if prepend_bos else ids

    def encode_batch(self, texts, prepend_bos=False):
        """Much faster for many texts at once. Used in data prep."""
        out = self.tok.encode_batch(texts, add_special_tokens=False)
        if prepend_bos:
            return [[self.bos_id] + e.ids for e in out]
        return [e.ids for e in out]

    def decode(self, ids, skip_special=False):
        return self.tok.decode(ids, skip_special_tokens=skip_special)

    def render_conversation(self, messages, max_len=1024):
        """
        messages: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        Returns ids and mask of the same length.
        mask is 1 on the assistant's words and <|assistant_end|>, 0 everywhere else.
        """
        ids, mask = [self.bos_id], [0]

        for m in messages:
            if m["role"] == "user":
                part = [self.user_start] + self.encode(m["content"]) + [self.user_end]
                ids += part
                mask += [0] * len(part)

            elif m["role"] == "assistant":
                ids.append(self.assistant_start)
                mask.append(0)
                part = self.encode(m["content"]) + [self.assistant_end]
                ids += part
                mask += [1] * len(part)

            else:
                raise ValueError(f"unknown role: {m['role']}")

        return ids[:max_len], mask[:max_len]

    def render_for_completion(self, messages):
        """Used when chatting. Ends with <|assistant_start|> so the model writes the reply."""
        if messages and messages[-1]["role"] == "assistant":
            messages = messages[:-1]
        ids, _ = self.render_conversation(messages, max_len=10**9)
        return ids + [self.assistant_start]


if __name__ == "__main__":
    path = "artifacts/tokenizer/tokenizer.json"
    if not os.path.exists(path):
        path = "artifacts/tokenizer/tokenizer_test.json"
    tok = ChatTokenizer(path)

    convo = [
        {"role": "user", "content": "What is 2 plus 2?"},
        {"role": "assistant", "content": "2 plus 2 is 4."},
        {"role": "user", "content": "Thanks!"},
        {"role": "assistant", "content": "You're welcome."},
    ]
    ids, mask = tok.render_conversation(convo)
    print(f"{len(ids)} tokens\n")
    for i, m in zip(ids, mask):
        print(m, repr(tok.decode([i])))

    print("\nfor chatting:")
    print(tok.decode(tok.render_for_completion(convo[:3])))