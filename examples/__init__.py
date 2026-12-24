"""Small, reusable example files shipped with the workbench."""

from importlib.resources import files


def example_csv(name: str) -> bytes:
    return files(__name__).joinpath(f"{name}.csv").read_bytes()
