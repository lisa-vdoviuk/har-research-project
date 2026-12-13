"""Entry point for the initial dataset audit."""

from pathlib import Path


def main() -> None:
    """Print the location that the future audit will inspect."""
    print(f"Dataset root: {Path('Data').resolve()}")
    print("TODO: validate schemas, sampling intervals, and missingness.")


if __name__ == "__main__":
    main()
