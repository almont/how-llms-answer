"""Command line: uv run python -m textgen "A day at Copacabana beach" [--temperature 0.8] [--inside] [--versus 1.2]"""

import argparse
import sys

from textgen import config
from textgen.generate import Piece, Result, first_split, generate

REASONS = {"stop": "the model drew its end piece", "length": f"it reached the limit of {config.MAX_PIECES} pieces"}


def visible(piece: str) -> str:
    """Show spaces and line breaks, which are part of the pieces."""
    return piece.replace(" ", "·").replace("\n", "↵")


def bets(piece: Piece) -> str:
    return "  ".join(f"{visible(b.piece)} {b.probability:.0%}" for b in piece.bets)


def written(theme: str, temperature: float, inside: bool) -> Result:
    result = generate(theme, temperature, on_piece=lambda p: print(p.text, end="", flush=True))
    print("\n")
    if inside:
        for n, piece in enumerate(result.pieces, 1):
            mark = " " if piece.favourite else "*"
            print(f"{n:4} {mark} {visible(piece.text):<16} {piece.probability:6.1%}   {bets(piece)}")
        print("\n* the draw did not pick the strongest bet\n")
    print(f"{len(result.pieces)} pieces, {result.surprises} not the favourite, "
          f"temperature {temperature}; stopped because {REASONS.get(result.reason, result.reason)}.")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("theme")
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--inside", action="store_true", help="list every piece with the model's bets")
    parser.add_argument("--versus", type=float, metavar="T",
                        help="also write at temperature T and show where the two texts split")
    args = parser.parse_args(argv)

    if args.versus is not None:
        print(f"== A · temperature {args.temperature}\n")
    a = written(args.theme, args.temperature, args.inside)
    if args.versus is None:
        return 0

    print(f"\n== B · temperature {args.versus}\n")
    b = written(args.theme, args.versus, args.inside)
    split = first_split(a, b)
    print("\n== Where they split")
    if split is None:
        print("The two texts are identical.")
    elif split >= min(len(a.pieces), len(b.pieces)):
        print(f"Identical for the first {split} pieces; then one of them stops.")
    else:
        shared = "".join(p.text for p in a.pieces[:split])
        print(f"Identical for the first {split} pieces, then different at piece {split + 1}, after:")
        print(f"  …{shared[-80:]}")
        print(f"  A drew {visible(a.pieces[split].text):<14} bets: {bets(a.pieces[split])}")
        print(f"  B drew {visible(b.pieces[split].text):<14} bets: {bets(b.pieces[split])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
