"""Continue a checkpoint into a new run, optionally changing learning settings."""

import argparse

from rl_preflighter.engine import branch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--updates", type=int, default=200, help="Additional updates")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--entropy-cost", type=float)
    args = parser.parse_args()
    branch(
        args.source,
        args.output,
        args.checkpoint,
        args.updates,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        entropy_cost=args.entropy_cost,
    )


if __name__ == "__main__":
    main()
