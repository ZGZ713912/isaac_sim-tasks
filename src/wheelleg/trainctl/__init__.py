"""Cooperative in-process and disk-backed training lifecycle control."""
import sys


def main(argv=None):
    """Match the routes of the standalone installer, without importing Torch."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["wheelbipe"]:
        from .managed_training import main as managed

        return managed(args[1:])
    from .training_control import main as resident

    return resident(args[1:] if args[:1] == ["wheel-leg"] else args)
