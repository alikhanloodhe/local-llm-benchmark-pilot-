"""Command-line chat loop for the local Ollama assistant."""

from __future__ import annotations

import argparse

from app.ollama_client import OllamaClient, OllamaError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with a local Ollama model.")
    parser.add_argument("--model", default="llama3.2:3b", help="Ollama model name to use.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama API base URL.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = OllamaClient(base_url=args.base_url)

    print(f"Local AI Assistant ({args.model})")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            prompt = input("> Ask something: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        if prompt.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return
        if not prompt:
            continue

        try:
            response = client.generate(
                model=args.model,
                prompt=prompt,
                temperature=args.temperature,
                stream=False,
            )
        except OllamaError as exc:
            print(f"Ollama error: {exc}")
            continue

        print(f"\n{response.response.strip()}\n")


if __name__ == "__main__":
    main()

