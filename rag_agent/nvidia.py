"""Keep provider failures and credentials out of browser responses."""

import logging
import os
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class NVIDIAServiceError(RuntimeError):
    """A hosted model call failed."""


def require_api_key() -> None:
    if not os.getenv("NVIDIA_API_KEY", "").strip():
        raise ValueError("Set the NVIDIA_API_KEY environment variable before starting.")


@contextmanager
def nvidia_request(operation: str):
    try:
        yield
    except Exception as exc:  # noqa: BLE001
        # The SDK can raise plain Exception for HTTP failures. Its error text may
        # contain request details, so expose only a fixed message.
        logger.warning("NVIDIA %s failed (%s)", operation, type(exc).__name__)
        raise NVIDIAServiceError(
            f"NVIDIA {operation} failed. Check the API key, model access, or rate limit."
        ) from None
