"""Multi-skill agent: routes a free-form prompt to up to two skills with LangGraph."""

import logging

__version__ = "0.1.0"

# Library convention: stay silent unless the application configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())
