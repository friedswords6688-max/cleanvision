import hashlib
import multiprocessing
from typing import Any, Dict, List, Optional, Union

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from cleanvision.dataset.base_dataset import Dataset
from cleanvision.issue_managers import register_issue_manager, IssueType
from cleanvision.issue_managers._duplicate_hashes import (
    group_hashes,
    validate_reference_hashes,
)
from cleanvision.utils.base_issue_manager import IssueManager
from cleanvision.utils.constants import SETS, DUPLICATE, MAX_PROCS
from cleanvision.utils.utils import get_is_issue_colname, get_score_colname


def get_hash(image: Image.Image, params: Dict[str, Any]) -> str:
    hash_type, hash_size = params["hash_type"], params.get("hash_size", None)
    supported_types = ["md5", "whash", "phash", "ahash", "dhash", "chash"]
    if hash_type not in supported_types:
        raise ValueError(
            f"Hash type `{hash_type}` is not supported. Must be one of: {supported_types}"
        )

    if hash_type == "md5":
        pixels = np.asarray(image)
        return hashlib.md5(pixels.tobytes()).hexdigest()

    if not isinstance(hash_size, int):
        raise ValueError("hash_size must be declared as a int in params")

    if hash_type == "whash":
        return str(imagehash.whash(image, hash_size=hash_size))
    elif hash_type == "phash":
        return str(imagehash.phash(image, hash_size=hash_size))
    elif hash_type == "ahash":
        return str(imagehash.average_hash(image, hash_size=hash_size))
    elif hash_type == "dhash":
        return str(imagehash.dhash(image, hash_size=hash_size))
    elif hash_type == "chash":
        return str(imagehash.colorhash(image, binbits=hash_size))
    else:
        raise ValueError("hash_type not supported")


def compute_hash(
    index: Union[int, str],
    dataset: Dataset,
    to_compute: List[str],
    params: Dict[str, Any],
) -> Dict[str, Union[str, int]]:
    image = dataset[index]
    result: Dict[str, Union[str, int]] = {"index": index}
    if image:
        for issue_type in to_compute:
            result[issue_type] = get_hash(image, params[issue_type])
    return result


def compute_hash_wrapper(args: Dict[str, Any]) -> Dict[str, Union[str, int]]:
    return compute_hash(**args)


@register_issue_manager(DUPLICATE)
class DuplicateIssueManager(IssueManager):
    issue_name: str = DUPLICATE
    visualization: str = "image_sets"

    def __init__(self) -> None:
        super().__init__()
        self.issue_types: List[str] = []
        self.params = self.get_default_params()

    def get_default_params(self) -> Dict[str, Any]:
        return {
            IssueType.EXACT_DUPLICATES.value: {"hash_type": "md5"},
            IssueType.NEAR_DUPLICATES.value: {"hash_type": "phash", "hash_size": 8},
        }

    def update_params(self, params: Dict[str, Any]) -> None:
        for issue_type in self.params:
            if "reference_hashes" in params.get(issue_type, {}):
                raise ValueError("Pass reference_hashes directly to find_issues()")
            non_none_params = {
                k: v for k, v in params.get(issue_type, {}).items() if v is not None
            }
            self.params[issue_type] = {**self.params[issue_type], **non_none_params}

    def _get_issue_types_to_compute(
        self, issue_types: List[str], imagelab_info: Dict[str, Any]
    ) -> List[str]:
        """Gets issue type for which computation needs to be done

        Only exact duplicate results are reused.
        Near duplicate hash computation is always done if specified in issue_types
        to reduce code complexity as it is parametric.

        Parameters
        ----------
        imagelab_info

        Returns
        -------
        to_compute : list
                     List of issue_types to run computation for
        """
        to_compute = []
        if SETS not in imagelab_info.get(IssueType.EXACT_DUPLICATES.value, {}):
            to_compute.append(IssueType.EXACT_DUPLICATES.value)
        if IssueType.NEAR_DUPLICATES.value in issue_types:
            to_compute.append(IssueType.NEAR_DUPLICATES.value)
        return to_compute

    def find_issues(
        self,
        *,
        params: Optional[Dict[str, Any]] = None,
        dataset: Optional[Dataset] = None,
        imagelab_info: Optional[Dict[str, Any]] = None,
        n_jobs: Optional[int] = None,
        verbose: Optional[bool] = None,
        reference_hashes: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> None:
        super().find_issues(**kwargs)
        assert params is not None
        assert imagelab_info is not None
        assert dataset is not None
        assert n_jobs is not None

        self.issue_types = list(params.keys())
        self.update_params(params)

        exact, near = IssueType.EXACT_DUPLICATES.value, IssueType.NEAR_DUPLICATES.value
        near_params = self.params[near] if near in self.issue_types else None
        if self.params[exact]["hash_type"] != "md5":
            raise ValueError("exact_duplicates requires hash_type='md5'")
        if near_params is not None:
            method = near_params["hash_type"]
            if method not in ("whash", "phash", "ahash", "dhash", "chash"):
                raise ValueError(f"Unsupported near_duplicates hash_type: {method}")
            size = near_params["hash_size"]
            minimum = 1 if method in ("whash", "chash") else 2
            if type(size) is not int or size < minimum:
                raise ValueError(f"hash_size must be an integer >= {minimum}")
            if method == "whash" and size & (size - 1):
                raise ValueError("whash hash_size must be a power of two")
        self.issues = pd.DataFrame(index=dataset.index)
        if reference_hashes is not None:
            validate_reference_hashes(reference_hashes, self.issues.index, near_params)

        # Reuse local MD5 values, never groups formed with a previous reference table.
        cached = imagelab_info.get(exact, {}).get("hashes")
        complete = cached is not None and self.issues.index.isin(cached.index).all()
        to_compute = self._get_issue_types_to_compute(
            self.issue_types, imagelab_info if complete else {}
        )
        computed = self._compute_hashes(dataset, to_compute, n_jobs, verbose)
        hashes = pd.DataFrame(index=self.issues.index)
        hashes["md5"] = computed[exact] if exact in to_compute else cached["md5"]
        if near_params is not None:
            hashes["near_hash"] = computed[near]
            hashes["hash_type"] = near_params["hash_type"]
            hashes["hash_size"] = near_params["hash_size"]
        # A failed image read has no digest and cannot be a duplicate.
        hashes = hashes.dropna()
        if reference_hashes is not None and len(reference_hashes):
            hashes = pd.concat([reference_hashes[hashes.columns], hashes])

        groups = {exact: group_hashes(hashes["md5"])}
        if near_params is not None:
            groups[near] = group_hashes(hashes["near_hash"])
        self._update_info(self.issue_types, groups, imagelab_info)
        self.info[exact]["hashes"] = hashes[["md5"]]
        if near_params is not None:
            self.info[near]["hashes"] = hashes
        if exact not in self.issue_types and exact in imagelab_info:
            # A near-only check must not replace a previous exact check's results.
            del self.info[exact]
        self._update_issues()
        self._update_summary()

    def _compute_hashes(
        self,
        dataset: Dataset,
        to_compute: List[str],
        n_jobs: int,
        verbose: Optional[bool],
    ) -> pd.DataFrame:
        if not to_compute:
            return pd.DataFrame(index=dataset.index)

        results: List[Dict[str, Union[str, int]]] = []
        if n_jobs == 1:
            for idx in tqdm(
                dataset.index, leave=verbose, desc="Computing hashes", smoothing=0
            ):
                results.append(compute_hash(idx, dataset, to_compute, self.params))
        else:
            args = [
                {
                    "index": idx,
                    "dataset": dataset,
                    "to_compute": to_compute,
                    "params": self.params,
                }
                for idx in dataset.index
            ]
            chunksize = max(1, len(args) // MAX_PROCS)
            with multiprocessing.Pool(n_jobs) as p:
                results = list(
                    tqdm(
                        p.imap_unordered(
                            compute_hash_wrapper, args, chunksize=chunksize
                        ),
                        total=len(dataset),
                        leave=verbose,
                        desc="Computing hashes",
                        smoothing=0,
                    )
                )

        return pd.DataFrame(results, columns=["index", *to_compute]).set_index("index")

    def _update_summary(self) -> None:
        summary_dict = {}
        for issue_type in self.issue_types:
            summary_dict[issue_type] = self._compute_summary(
                self.issues[get_is_issue_colname(issue_type)]
            )
        summary_df = pd.DataFrame.from_dict(summary_dict, orient="index")
        self.summary = summary_df.reset_index()
        self.summary = self.summary.rename(columns={"index": "issue_type"})
        self.summary = self.summary.astype({"issue_type": str})

    def _update_issues(self) -> None:
        score_df = pd.DataFrame(index=self.issues.index)
        score_df[get_score_colname(IssueType.EXACT_DUPLICATES.value)] = np.ones(
            len(score_df)
        )
        score_df[get_score_colname(IssueType.NEAR_DUPLICATES.value)] = np.ones(
            len(score_df)
        )

        for issue_type in self.issue_types:
            score_col = get_score_colname(issue_type)
            for s in self.info[issue_type][SETS]:
                score = 1.0 / len(
                    s
                )  # will never be 0 because all images in this set are duplicated
                local = [index for index in s if index in score_df.index]
                if local:
                    score_df.loc[local, score_col] = score

            self.issues = self.issues.join(score_df[[score_col]])
            self.issues[get_is_issue_colname(issue_type)] = [
                False if x == 1 else True for x in self.issues[score_col]
            ]

    def _update_info(
        self,
        issue_types: List[str],
        issue_type_hash_mapping: Dict[str, Any],
        imagelab_info: Dict[str, Any],
    ) -> None:
        num_sets = "num_sets"
        if IssueType.EXACT_DUPLICATES.value in issue_type_hash_mapping:
            self.info[IssueType.EXACT_DUPLICATES.value] = {
                SETS: self._get_duplicate_sets(
                    issue_type_hash_mapping[IssueType.EXACT_DUPLICATES.value]
                )
            }
        else:
            self.info[IssueType.EXACT_DUPLICATES.value] = {
                SETS: imagelab_info[IssueType.EXACT_DUPLICATES.value][SETS]
            }
        self.info[IssueType.EXACT_DUPLICATES.value][num_sets] = len(
            self.info[IssueType.EXACT_DUPLICATES.value][SETS]
        )

        if IssueType.NEAR_DUPLICATES.value in issue_types:
            self.info[IssueType.NEAR_DUPLICATES.value] = {
                SETS: self._get_duplicate_sets(
                    issue_type_hash_mapping[IssueType.NEAR_DUPLICATES.value]
                )
            }
            self._remove_exact_duplicates_from_near()
            self.info[IssueType.NEAR_DUPLICATES.value][num_sets] = len(
                self.info[IssueType.NEAR_DUPLICATES.value][SETS]
            )

    def _remove_exact_duplicates_from_near(self) -> None:
        exact_sets = {
            frozenset(s) for s in self.info[IssueType.EXACT_DUPLICATES.value][SETS]
        }
        updated_sets = []
        for s in self.info[IssueType.NEAR_DUPLICATES.value][SETS]:
            if frozenset(s) not in exact_sets:
                updated_sets.append(s)
        self.info[IssueType.NEAR_DUPLICATES.value][SETS] = updated_sets

    @staticmethod
    def _get_duplicate_sets(hash_image_mapping: Dict[str, str]) -> List[str]:
        duplicate_sets = []
        for hash, images in hash_image_mapping.items():
            if len(images) > 1:
                duplicate_sets.append(images)
        return duplicate_sets
