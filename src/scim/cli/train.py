from __future__ import annotations

import argparse
from pathlib import Path

from scim.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SCIM with validation selection")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
