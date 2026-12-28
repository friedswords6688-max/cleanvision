"""Validation for the indexed hash tables shared between image batches."""

import re
from numbers import Integral
from typing import Any, Dict, List, Optional, Union

import pandas as pd


def group_hashes(values: "pd.Series[str]") -> Dict[str, List[Union[str, int]]]:
    """Keep only duplicate buckets, in reference then dataset order."""
    groups: Dict[str, List[Union[str, int]]] = {}
    for index, digest in values[values.duplicated(keep=False)].items():
        groups.setdefault(digest, []).append(index)
    return groups


def _check_digests(table: pd.DataFrame, column: str, bits: int) -> None:
    width = (bits + 3) // 4
    pattern = re.compile(rf"[0-9a-f]{{{width}}}")
    for value in table[column]:
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise ValueError(
                f"reference_hashes column '{column}' must contain {width}-digit "
                "lowercase hexadecimal strings"
            )


def validate_reference_hashes(
    table: pd.DataFrame, current_ids: pd.Index, near_params: Optional[Dict[str, Any]]
) -> None:
    if not isinstance(table, pd.DataFrame):
        raise ValueError("reference_hashes must be a pandas DataFrame indexed by ID")
    if len(table) == 0:
        return

    if not table.index.is_unique:
        raise ValueError("reference_hashes must have unique image IDs")
    if any(
        isinstance(i, bool)
        or not isinstance(i, (str, Integral))
        or (isinstance(i, str) and not i.strip())
        for i in table.index
    ):
        raise ValueError("reference_hashes IDs must be nonempty strings or integers")
    if current_ids.isin(table.index).any():
        raise ValueError("reference_hashes IDs overlap with the current dataset")

    schemas = [{"md5", "near_hash", "hash_type", "hash_size"}]
    if near_params is None:
        schemas.append({"md5"})
    if not table.columns.is_unique or set(table.columns) not in schemas:
        raise ValueError(
            "reference_hashes requires an ID index and columns "
            "md5, near_hash, hash_type, hash_size (md5 alone for exact checks)"
        )
    _check_digests(table, "md5", 128)
    if near_params is None:
        return

    for key in ("hash_type", "hash_size"):
        expected = near_params[key]
        values = table[key]
        if (
            values.isna().any()
            or (key == "hash_size" and not pd.api.types.is_integer_dtype(values))
            or not values.eq(expected).all()
        ):
            raise ValueError(f"reference_hashes {key} must match {expected!r}")

    # Colorhash encodes 14 color bins, with hash_size bits per bin.
    size = near_params["hash_size"]
    bits = 14 * size if near_params["hash_type"] == "chash" else size * size
    _check_digests(table, "near_hash", bits)
