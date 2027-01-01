"""Public interface for TFS-Diff."""

import logging

from .model import MODEL_NAME, TFSDiff

__all__ = ["MODEL_NAME", "TFSDiff", "create_model"]


def create_model(opt):
    tfs_diff = TFSDiff(opt)
    logging.getLogger("base").info("Created %s", MODEL_NAME)
    return tfs_diff
