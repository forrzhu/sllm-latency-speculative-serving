"""Measurement client for the speculative-decoding serving pilot.

Status: tested locally against tools/mock_server.py only. Nothing in this
package has run against a real vLLM server or a GPU.
"""

__version__ = "0.1.0"

# Closed set of terminal statuses. loadgen never writes anything else.
TERMINAL_STATUSES = (
    "success",
    "http_error",
    "client_timeout",
    "cancelled_by_client",
    "unfinished_at_drain",
    "invalid_zero_tokens",
    "connection_error",
)
