################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import shutil
import sys
from datetime import datetime
from typing import Union

import lightning as L
import torch
from tqdm import tqdm
from tqdm.utils import disp_len

from tace import __version__
from tace.utils.env import is_rank_0

LOG_LEVELS = {
    10: logging.DEBUG,
    20: logging.INFO,
    30: logging.WARNING,
    40: logging.ERROR,
    50: logging.CRITICAL,
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def num_params(model) -> int:
    """Return the number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def log_parameters(model) -> None:
    """Log trainable parameter counts for the model and each parameter tensor."""
    if hasattr(model, "finetune_config"):
        from tace.training.finetune import finetune_summary

        logging.info("Fine-tuning parameters:\n%s", finetune_summary(model))
    else:
        logging.info("Trainable parameters: %s", f"{num_params(model):,}")
    if not logging.getLogger().isEnabledFor(logging.DEBUG):
        return
    for name, param in model.named_parameters():
        if param.requires_grad:
            logging.debug("Layer: %s, Number of parameters: %s", name, param.numel())


class TerminalHandler(logging.StreamHandler):
    """Wrap console messages at the current terminal width above active progress bars."""

    def format(self, record):
        message = super().format(record)
        if not self.stream.isatty():
            return message
        width = max(1, shutil.get_terminal_size().columns - 1)
        indent = " " * min(len(record.levelname) + 3, width // 2)
        lines = []
        for line in message.expandtabs().split("\n"):
            while disp_len(line[: width + 1]) > width:
                stop = min(width, len(line))
                while stop > len(indent) + 1 and disp_len(line[:stop]) > width:
                    stop -= 1
                boundary = line.rfind(" ", len(indent) + 1, stop + 1)
                cut = boundary if boundary > 0 else stop
                lines.append(line[:cut])
                line = indent + line[cut:].lstrip()
            lines.append(line)
        return "\n".join(lines)

    def emit(self, record):
        if not self.stream.isatty():
            return super().emit(record)
        try:
            tqdm.write(self.format(record), file=self.stream)
            self.flush()
        except Exception:
            self.handleError(record)


def rank_filter(record):
    return record.levelno >= logging.ERROR or is_rank_0()


def set_logger(_level: Union[int, str] = "info", _rank_zero_only: bool = True) -> None:
    """Configure training logs without changing the global logging functions."""
    root = logging.getLogger()
    if not root.handlers:
        root.addHandler(TerminalHandler())
    formatter = logging.Formatter("[%(levelname)s] %(message)s")
    for i, handler in enumerate(root.handlers):
        if type(handler) is logging.StreamHandler:
            terminal = TerminalHandler(handler.stream)
            terminal.setLevel(handler.level)
            terminal.filters = handler.filters.copy()
            root.handlers[i] = handler = terminal
        if isinstance(handler, (TerminalHandler, logging.FileHandler)):
            handler.setFormatter(formatter)
            if _rank_zero_only:
                handler.addFilter(rank_filter)
            else:
                handler.removeFilter(rank_filter)
    root.setLevel(LOG_LEVELS[_level])
    lock_logger = logging.getLogger("filelock")
    if lock_logger.getEffectiveLevel() < logging.INFO:
        lock_logger.setLevel(logging.INFO)
    logging.info("Training started at %s", datetime.now().strftime("%Y-%m-%d %H:%M"))
    logging.info(
        "TACE %s | PyTorch %s | Lightning %s | Python %s",
        __version__,
        torch.__version__,
        L.__version__,
        sys.version.split()[0],
    )
