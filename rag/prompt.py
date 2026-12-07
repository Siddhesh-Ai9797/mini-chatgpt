"""
The one prompt format used for RAG, in training and in chat. Both must match exactly.
"""

INSTRUCTION = ("Use the passages to answer the question. "
               "If the answer is not in the passages, say that you could not find it.")

NOT_FOUND = [
    "I could not find the answer to that in the passages.",
    "The passages do not say, so I don't know the answer.",
    "I couldn't find that information in the passages I was given.",
]


def build_prompt(question, passages):
    """passages: list of {"title": ..., "text": ...}"""
    parts = [INSTRUCTION]
    for i, p in enumerate(passages, 1):
        parts.append(f"[{i}] {p['title']}: {p['text']}")
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)
