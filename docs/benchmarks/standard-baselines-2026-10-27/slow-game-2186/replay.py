"""Replay the preserved seed using the current installed baseline/engine code."""
import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from examples.evaluate_standard_baselines import play_game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rustmage", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    saved = json.loads(Path(__file__).with_name("game.json").read_text())
    game = {key: saved[key] for key in ("index", "pairing", "decks", "seed", "starting_player")}
    limits = SimpleNamespace(limit=6000, max_turns=80, game_timeout=60, rustmage=args.rustmage)
    result = asyncio.run(play_game(game, limits))
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
