import argparse

import torch
from torch import nn
from transformers import AutoTokenizer

from llm_forge.config import ExperimentConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a trained checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--tokenizer", default="tokenizer", help="Tokenizer directory or HF name")
    parser.add_argument("--max-tokens", type=int, default=200, help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str) -> nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    model = cfg.build_model().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def stream_completion(
    model: nn.Module,
    tokenizer,
    prompt: str,
    device: str,
    args: argparse.Namespace,
) -> None:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_token_id]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    print(prompt, end="", flush=True)
    generated: list[int] = []
    printed = 0
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        for idx_next in model.generate(
            idx, max_new_tokens=args.max_tokens, temperature=args.temperature
        ):
            token_id = int(idx_next.item())
            if token_id == tokenizer.eos_token_id:
                break
            generated.append(token_id)
            text = tokenizer.decode(generated)
            if text.endswith("\ufffd"):
                continue
            print(text[printed:], end="", flush=True)
            printed = len(text)
    print()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.seed is not None:
        torch.manual_seed(args.seed)

    model = load_model(args.checkpoint, device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    while True:
        prompt = input(">>> ")
        if not prompt:
            break
        stream_completion(model, tokenizer, prompt, device, args)


if __name__ == "__main__":
    main()