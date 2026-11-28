"""Read the installed Conversation Python workflow."""

import argparse
from importlib.metadata import metadata


def main() -> None:
    parser = argparse.ArgumentParser(prog="conversation")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("guide", help="Show the Python quick start and API examples.")
    parser.parse_args()
    print(metadata("conversation")["Description"])
