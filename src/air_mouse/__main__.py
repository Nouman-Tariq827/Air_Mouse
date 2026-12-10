"""Allow ``python -m air_mouse`` when ``src`` is on ``sys.path``."""

from .app import main

if __name__ == "__main__":
    raise SystemExit(main())
