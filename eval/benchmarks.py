"""
Public tests used to score the model after each stage.
"""


def hellaswag(model, tokenizer, n_examples):
    """For base models. Pick the ending with the lowest average loss. Random = 25 percent."""
    # TODO 1: Rowan/hellaswag validation split, 4 endings per example
    #   score each ending by mean cross entropy over the ending tokens only
    raise NotImplementedError


def multiple_choice(model, tokenizer, dataset, n_examples):
    """For chat models. ARC Easy, ARC Challenge, MMLU.
    Render question with choices, end with <|assistant_start|>,
    compare logits of the letters A, B, C, D at the next position."""
    # TODO 2
    raise NotImplementedError


def gsm8k(model, tokenizer, n_examples, max_new_tokens):
    """Generate with temperature 0, read the number after ####, exact match."""
    # TODO 3
    raise NotImplementedError
