"""Module entrypoint for python3 -m ferrite_coerc_eq."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
