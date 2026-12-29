"""Command line: uv run python -m textgen "A day at Copacabana beach" [--temperature 0.8] [--inside]"""

import argparse
import sys

from textgen import config
from textgen.generate import Finished, Result, stream

REASONS = {"stop": "the model drew its end piece", "length": f"it reached the limit of {config.MAX_PIECES} pieces"}


def visible(piece: str) -> str:
    """Show spaces and line breaks, which are part of the pieces."""
    return piece.replace(" ", "·").replace("\n", "↵")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("theme")
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--inside", action="store_true", help="list every piece with the model's bets")
    args = parser.parse_args(argv)

    result = Result("")
    for item in stream(args.theme, args.temperature):
        if isinstance(item, Finished):
            result.reason = item.reason
        else:
            result.pieces.append(item)
            print(item.text, end="", flush=True)
    print("\n")
    if args.inside:
        for n, piece in enumerate(result.pieces, 1):
            mark = " " if piece.favourite else "*"
            bets = "  ".join(f"{visible(b.piece)} {b.probability:.0%}" for b in piece.bets)
            print(f"{n:4} {mark} {visible(piece.text):<16} {piece.probability:6.1%}   {bets}")
        print("\n* the draw did not pick the strongest bet\n")
    print(f"{len(result.pieces)} pieces, {result.surprises} not the favourite, "
          f"temperature {args.temperature}; stopped because {REASONS.get(result.reason, result.reason)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
