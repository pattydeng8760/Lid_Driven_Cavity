import logging
import sys
from contextlib import contextmanager
from datetime import datetime


@contextmanager
def setup_logging(directory):
    """Mirror progress to the terminal and a dated case log."""
    path = directory / datetime.now().strftime('log_cavity_%Y-%m-%d_%H%M%S_%f.txt')
    logger = logging.Logger('cavity', logging.INFO)
    with path.open('w') as stream:
        logger.addHandler(logging.StreamHandler(sys.stdout))
        logger.addHandler(logging.StreamHandler(stream))
        logger.info('----> Log file %s', path)
        try:
            yield logger
        except Exception:
            logger.exception('Cavity solve failed')
            raise
        finally:
            for handler in logger.handlers:
                handler.close()
