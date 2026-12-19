import sys


def alias(top_level_name, module):
    """make import <name> return module."""
    sys.modules[top_level_name] = module
    return module
