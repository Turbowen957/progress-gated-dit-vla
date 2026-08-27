"""Build fixed 384-D language embeddings for the 10 LIBERO-Long tasks."""

import argparse
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

TASK_INSTRUCTIONS = [
    "turn on the stove and put the moka pot on it",
    "put the black bowl in the bottom drawer of the cabinet and close it",
    "put the yellow and white mug in the microwave and close it",
    "put both moka pots on the stove",
    "put both the alphabet soup and the cream cheese box in the basket",
    "put both the alphabet soup and the tomato sauce in the basket",
    "put both the cream cheese box and the butter in the basket",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "pick up the book and place it in the back compartment of the caddy",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output", default="libero_10_text_embs.pt")
    args = parser.parse_args()

    model = SentenceTransformer(args.model)
    embeddings = model.encode(TASK_INSTRUCTIONS, convert_to_tensor=True).detach().cpu().float()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, output)
    print(f"Saved {tuple(embeddings.shape)} language embeddings to {output}")


if __name__ == "__main__":
    main()
