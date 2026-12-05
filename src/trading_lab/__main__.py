"""Allow ``python -m trading_lab``."""

import sys

from .cli import main

sys.exit(main())
