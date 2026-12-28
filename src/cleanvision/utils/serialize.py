from __future__ import annotations

import io
import os
import pickle
import pickletools
import warnings
from copy import deepcopy
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np
import pandas as pd
from fsspec.implementations.local import LocalFileSystem

import cleanvision

if TYPE_CHECKING:  # pragma: no cover
    from cleanvision import Imagelab

# Constants:
OBJECT_FILENAME = "imagelab.pkl"
ISSUES_FILENAME = "issues.csv"
ISSUE_SUMMARY_FILENAME = "issue_summary.csv"
_NUMPY_CORE = "numpy.core" if np.__version__.startswith("1.") else "numpy._core"


# Exact global references used by saved local audits. Never trust a whole
# module: even the libraries below expose file readers and code execution.
_ALLOWED_GLOBALS = frozenset(
    {
        ("cleanvision.imagelab", "Imagelab"),
        ("cleanvision.dataset.fsspec_dataset", "FSDataset"),
        ("cleanvision.issue_managers.duplicate_issue_manager", "DuplicateIssueManager"),
        (
            "cleanvision.issue_managers.image_property_issue_manager",
            "ImagePropertyIssueManager",
        ),
        ("cleanvision.issue_managers.image_property", "AspectRatioProperty"),
        ("cleanvision.issue_managers.image_property", "BlurrinessProperty"),
        ("cleanvision.issue_managers.image_property", "BrightnessProperty"),
        ("cleanvision.issue_managers.image_property", "ColorSpaceProperty"),
        ("cleanvision.issue_managers.image_property", "EntropyProperty"),
        ("cleanvision.issue_managers.image_property", "SizeProperty"),
        ("fsspec.implementations.local", "LocalFileSystem"),
        ("builtins", "bytearray"),
        ("builtins", "complex"),
        ("builtins", "frozenset"),
        ("builtins", "list"),
        ("builtins", "set"),
        ("builtins", "slice"),
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
        ("pathlib", "Path"),
        ("pathlib", "PosixPath"),
        ("pathlib", "WindowsPath"),
        # NumPy 2 moved array reconstruction from core to _core.
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy", "bool"),
        ("numpy", "bool_"),
        ("numpy", "float32"),
        ("numpy", "float64"),
        ("numpy", "int32"),
        ("numpy", "int64"),
        ("numpy", "uint8"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        # pandas 2.x stores internal paths for classes that pandas 3 exports
        # under their public names. Both use the same block reconstruction.
        ("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked"),
        ("pandas._libs.internals", "_unpickle_block"),
        ("pandas._libs.missing", "NA"),
        ("pandas._libs.tslibs.offsets", "Day"),
        ("pandas.core.arrays.categorical", "Categorical"),
        ("pandas.core.arrays.datetimes", "DatetimeArray"),
        ("pandas.core.arrays.integer", "Int64Dtype"),
        ("pandas.core.arrays.integer", "IntegerArray"),
        ("pandas.core.arrays.string_", "StringArray"),
        ("pandas.core.arrays.string_", "StringDtype"),
        ("pandas.core.dtypes.dtypes", "CategoricalDtype"),
        ("pandas.core.frame", "DataFrame"),
        ("pandas.core.indexes.base", "Index"),
        ("pandas.core.indexes.base", "_new_Index"),
        ("pandas.core.indexes.category", "CategoricalIndex"),
        ("pandas.core.indexes.datetimes", "DatetimeIndex"),
        ("pandas.core.indexes.datetimes", "_new_DatetimeIndex"),
        ("pandas.core.indexes.multi", "MultiIndex"),
        ("pandas.core.indexes.range", "RangeIndex"),
        ("pandas.core.internals.managers", "BlockManager"),
        ("pandas.core.internals.managers", "SingleBlockManager"),
        ("pandas.core.series", "Series"),
        ("pandas", "Categorical"),
        ("pandas", "CategoricalDtype"),
        ("pandas", "CategoricalIndex"),
        ("pandas", "DataFrame"),
        ("pandas", "DatetimeIndex"),
        ("pandas", "Index"),
        ("pandas", "Int64Dtype"),
        ("pandas", "MultiIndex"),
        ("pandas", "NA"),
        ("pandas", "RangeIndex"),
        ("pandas", "Series"),
        ("pandas", "StringDtype"),
        ("pandas.arrays", "DatetimeArray"),
        ("pandas.arrays", "IntegerArray"),
        ("pandas.arrays", "StringArray"),
        ("pandas.arrays", "ArrowStringArray"),
        ("pyarrow.lib", "_restore_array"),
        ("pyarrow.lib", "py_buffer"),
        ("pyarrow.lib", "type_for_alias"),
    }
)


def _restore_local_filesystem(
    cls: type, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> LocalFileSystem:
    # fsspec's generic make_instance calls any callable supplied by the pickle.
    if cls is not LocalFileSystem:
        raise pickle.UnpicklingError(
            "Expected a local filesystem in saved Imagelab audit"
        )
    return LocalFileSystem(*args, **kwargs)


class RestrictedUnpickler(pickle.Unpickler):
    """Restrict reconstruction to the data types used by local Imagelab audits."""

    def __init__(self, file: BinaryIO) -> None:
        # Cached extension codes can bypass find_class. Inspect the same bytes
        # we load, without modifying the process-wide extension cache.
        data = io.BytesIO(file.read())
        try:
            for opcode, _, _ in pickletools.genops(data):
                if opcode.name in {"EXT1", "EXT2", "EXT4"}:
                    raise pickle.UnpicklingError("Pickle extensions are not supported")
        except ValueError as exc:
            raise pickle.UnpicklingError("Invalid saved Imagelab pickle") from exc
        if data.read(1):
            raise pickle.UnpicklingError("Unexpected data after saved Imagelab")
        data.seek(0)
        super().__init__(data, fix_imports=False)

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("fsspec.spec", "make_instance"):
            return _restore_local_filesystem
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(
                f"Disallowed global in saved Imagelab audit: {module}.{name}"
            )
        # Resolve only validated helpers against the installed NumPy. In
        # particular, NumPy 1.26 has no numpy._core.numeric compatibility shim.
        if module in {"numpy.core.numeric", "numpy._core.numeric"}:
            module = f"{_NUMPY_CORE}.numeric"
        elif module in {"numpy.core.multiarray", "numpy._core.multiarray"}:
            module = f"{_NUMPY_CORE}.multiarray"
        elif (module, name) == ("numpy", "bool"):
            return np.bool_
        return super().find_class(module, name)


class Serializer:
    @staticmethod
    def _save_issues(path: str, imagelab: Imagelab) -> None:
        """Saves the issues to disk."""
        issues_path = os.path.join(path, ISSUES_FILENAME)
        imagelab.issues.to_csv(issues_path)

        issue_summary_path = os.path.join(path, ISSUE_SUMMARY_FILENAME)
        imagelab.issue_summary.to_csv(issue_summary_path)

    @staticmethod
    def _validate_version(imagelab: Imagelab) -> None:
        current_version = cleanvision.__version__
        imagelab_version = imagelab.cleanvision_version
        if current_version != imagelab_version:
            warnings.warn(
                f"Saved Imagelab was created using different version of cleanvision "
                f"({imagelab_version}) than current version ({current_version}). "
                f"Things may be broken!"
            )

    @classmethod
    def serialize(cls, path: str, imagelab: Imagelab, force: bool) -> None:
        """Serializes the imagelab object to disk.

        Parameters
        ----------
        path : str
            Path to save the imagelab object to.

        imagelab : Imagelab
            The imagelab object to save.

        force : bool
            If True, will overwrite existing files at the specified path.

        Raises
        ------
        FileExistsError
            If `force` is set to False, and an existing path is specified for saving Imagelab instance.

        """
        path_exists = os.path.exists(path)
        if not path_exists:
            os.mkdir(path)
        else:
            if not force:
                raise FileExistsError("Please specify a new path or set force=True")
            print(
                f"WARNING: Existing files will be overwritten by newly saved files at: {path}"
            )

        # Save the issues to disk.
        cls._save_issues(path=path, imagelab=imagelab)

        # clear issues and issue_summary
        imagelab_copy = deepcopy(imagelab)
        imagelab_copy.issues = None
        imagelab_copy.issue_summary = None

        # Save the imagelab object to disk.
        with open(os.path.join(path, OBJECT_FILENAME), "wb") as f:
            pickle.dump(imagelab_copy, f)

        print(f"Saved Imagelab to folder: {path}")
        print(
            "The data path and dataset must be not be changed to maintain consistent state when loading this Imagelab"
        )

    @classmethod
    def deserialize(cls, path: str) -> Imagelab:
        """Deserializes the imagelab object from disk.

        Parameters
        ----------
        path: str
            Path to the saved Imagelab folder previously specified in :py:meth:`_Serializer.serialize` (not the individual pickle file).

        Returns
        -------
        Imagelab

        Raises
        ------
        ValueError:
            If the path specified for imagelab folder does not exist

        """

        if not os.path.exists(path):
            raise ValueError(f"No folder found at specified path: {path}")

        with open(os.path.join(path, OBJECT_FILENAME), "rb") as f:
            imagelab: Imagelab = RestrictedUnpickler(f).load()

        if type(imagelab) is not cleanvision.Imagelab:
            raise pickle.UnpicklingError("Expected an Imagelab instance in saved audit")
        cls._validate_version(imagelab)

        # Load the issues from disk.
        issues_path = os.path.join(path, ISSUES_FILENAME)
        imagelab.issues = pd.read_csv(issues_path, index_col=0)

        issue_summary_path = os.path.join(path, ISSUE_SUMMARY_FILENAME)
        imagelab.issue_summary = pd.read_csv(issue_summary_path, index_col=0)

        print("Successfully loaded Imagelab")
        return imagelab
