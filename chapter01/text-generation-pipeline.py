import torch
from transformers import pipeline

classifier = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M-Instruct",  # or another small instruct model
    dtype=torch.bfloat16,
    device="mps",)
results = classifier("Tell me about myself")

print(results)