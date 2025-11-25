"""core package initializer for SIPIT attack code

Exports: AttackCore from sipit_attack
"""

try:
    from .attack_core import AttackCore  # type: ignore

    __all__ = ["AttackCore"]
except Exception:
    # If torch or other dependencies are missing, defer raising import errors
    # until the user tries to instantiate AttackCore. This helps allow basic
    # package import time operations (docs, linting) to succeed even when the
    # heavy ML dependencies are not installed.
    __all__ = []
