"""Replay saved training updates and check that the learner state matches."""

import argparse
import json

from rl_preflighter.inspection import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--from-checkpoint", type=int, default=0)
    parser.add_argument("--through", type=int)
    args = parser.parse_args()
    result = replay(args.run, start=args.from_checkpoint, end=args.through)
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
