"""Gate G3: freeze the protocol before any official test access.

  python -m scripts.lock_protocol --note "all members approved"
  git add results/protocol_lock.json && git commit -m "Protocol lock" && git tag protocol-lock

After this, changing any config, fit/dev cache or fitted calibrator makes
test extraction and evaluation refuse to run.
"""

import argparse

from src.protocol import create_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    lock = create_lock(note=args.note)
    print(f"Locked {len(lock['files'])} files at {lock['created_utc']} (commit {lock['git_commit'][:8] or 'n/a'}).")
    print("Now commit results/protocol_lock.json and run: git tag protocol-lock")


if __name__ == "__main__":
    main()
