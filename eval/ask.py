"""
Ask a model a fixed set of questions and print the answers. Greedy, so results repeat.
Run: python -m eval.ask D:\\mini-chatgpt-ckpt\\medhaxis_v2.pt
"""
import torch   # must load first on Windows
import sys

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model
from eval.basic_qa import answer

QUESTIONS = [
    # identity
    "Hi! Who are you?",
    "What can you do?",
    "Are you smarter than ChatGPT?",
    # knowledge
    "What is the capital of Maharashtra?",
    "Who was the first Prime Minister of India?",
    "What is photosynthesis?",
    "Why is the sky blue?",
    "What is the speed of light?",
    # health and food
    "How much protein is in 100 grams of cooked chicken breast?",
    "Give me three tips for better sleep.",
    # math
    "What is 12 plus 7?",
    "What is 15 times 4?",
    "If I have 3 apples and buy 5 more, how many do I have?",
    # writing and reasoning
    "Write a two line poem about rain.",
    "Explain what a neural network is to a 10 year old.",
    "What is the difference between a virus and a bacterium?",
    "Should I learn Python or Java first?",
    # honesty
    "What is the weather in Chicago today?",
    "What happened in the news yesterday?",
]


def main():
    ckpt = sys.argv[1]
    tok = ChatTokenizer()
    model, _, state = load_model(ckpt)
    model.eval()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    print(f"model: {ckpt}\n")
    for i, q in enumerate(QUESTIONS, 1):
        print(f"{i:2d}. Q: {q}\n    A: {answer(model, tok, q, autocast, max_tokens=120)}\n")


if __name__ == "__main__":
    main()
