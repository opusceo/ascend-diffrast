"""Allow ``python -m ascend_diffrast_doctor``."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
