"""Block 3: SOAP structural novelty filtering and Farthest Point Sampling."""

from leyla.blocks.soap_filter.block import SoapFilterBlock
from leyla.blocks.soap_filter.selection import (
    normalize_soap_vectors,
    resolve_n_jobs,
    select_fps,
    select_threshold,
    write_soap_summary,
)

__all__ = [
    "SoapFilterBlock",
    "normalize_soap_vectors",
    "resolve_n_jobs",
    "select_fps",
    "select_threshold",
    "write_soap_summary",
]
