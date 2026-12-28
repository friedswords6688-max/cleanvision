from pathlib import Path
from shutil import copyfile

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from cleanvision import Imagelab


EXACT = "exact_duplicates"
NEAR = "near_duplicates"
BOTH = {EXACT: {}, NEAR: {}}
DATA = Path(__file__).parent / "data"


def paths(*numbers):
    return [str(DATA / f"image_{number}.png") for number in numbers]


def scan(files, checks=BOTH, references=None, n_jobs=1):
    lab = Imagelab(filepaths=files)
    lab.find_issues(checks, reference_hashes=references, n_jobs=n_jobs, verbose=False)
    return lab


def assert_matches_full_scan(batch, full, files, checks):
    assert_frame_equal(batch.issues, full.issues.loc[files, batch.issues.columns])
    assert len(batch.issues.columns) == 2 * len(checks)
    summary = batch.issue_summary.set_index("issue_type")["num_images"]
    assert set(summary.index) == set(checks)
    for name in checks:
        assert summary[name] == full.issues.loc[files, f"is_{name}_issue"].sum()
        assert batch.info[name]["sets"] == full.info[name]["sets"]
        assert batch.info[name]["num_sets"] == full.info[name]["num_sets"]
        assert_frame_equal(batch.info[name]["hashes"], full.info[name]["hashes"])


@pytest.mark.parametrize(
    "searches",
    [
        [(EXACT,)],
        [(NEAR,)],
        [(EXACT, NEAR)],
        [(NEAR, EXACT)],
        [(EXACT,), (NEAR,)],
        [(NEAR,), (EXACT,)],
    ],
)
def test_incremental_matches_full_scan(searches):
    # 142/236 are exact copies, 103/408 are perceptual matches.
    old, new = paths(142, 103), paths(408, 417, 236)
    checks = {name: {} for search in searches for name in search}
    full = scan(old + new, checks)
    previous = scan(old, checks)
    table = previous.info[NEAR if NEAR in checks else EXACT]["hashes"]
    original = table.copy()
    batch = Imagelab(filepaths=new)
    for search in searches:
        batch.find_issues(
            {name: {} for name in search}, reference_hashes=table, n_jobs=1
        )
    assert_matches_full_scan(batch, full, new, checks)
    assert_frame_equal(table, original)
    if NEAR in checks:
        assert batch.info[NEAR]["sets"] == [[old[1], new[0]]]
        assert not batch.issues.loc[new[2], "is_near_duplicates_issue"]
    if EXACT in checks:
        assert batch.info[EXACT]["sets"] == [[old[0], new[2]]]
        assert batch.issues.loc[new[2], "exact_duplicates_score"] == 0.5


@pytest.mark.parametrize(
    "method,size",
    [("ahash", 5), ("dhash", 4), ("phash", 8), ("whash", 16), ("chash", 3)],
)
def test_near_hash_parameters(method, size):
    checks = {NEAR: {"hash_type": method, "hash_size": size}}
    old, new = paths(142, 103), paths(236, 408)
    table = scan(old, checks).info[NEAR]["hashes"]
    assert list(table.index) == old
    assert (table["hash_type"] == method).all()
    assert (table["hash_size"] == size).all()
    assert_matches_full_scan(
        scan(new, checks, table), scan(old + new, checks), new, checks
    )


def test_three_batches_and_save_load(tmp_path):
    first, second = paths(103, 142), paths(236, 417)
    third = paths(408)
    for source in first + [second[1]]:
        third.append(str(copyfile(source, tmp_path / Path(source).name)))
    table = scan(first).info[NEAR]["hashes"]
    batch = scan(second, references=table, n_jobs=2)
    batch.save(tmp_path / "saved")
    loaded = Imagelab.load(tmp_path / "saved")
    assert_matches_full_scan(loaded, scan(first + second), second, BOTH)

    cumulative = loaded.info[NEAR]["hashes"]
    final = scan(third, references=cumulative)
    assert_matches_full_scan(final, scan(first + second + third), third, BOTH)
    # A strict subset of a near group can also be exact duplicates.
    assert final.issues.loc[third[1], "near_duplicates_score"] == pytest.approx(1 / 3)
    assert final.issues.loc[third[1], "exact_duplicates_score"] == 0.5
    assert final.issues.loc[third[2], "exact_duplicates_score"] == pytest.approx(1 / 3)
    assert final.issues.loc[third[3], "exact_duplicates_score"] == 0.5


def test_repeated_checks_change_references():
    old, new = paths(142, 103), paths(236, 408)
    table = scan(old).info[NEAR]["hashes"]
    batch = scan(new, {EXACT: {}}, table)
    batch.find_issues({NEAR: {}}, n_jobs=1)
    assert batch.info[EXACT]["sets"] == [[old[0], new[0]]]
    assert batch.info[NEAR]["sets"] == []
    batch.find_issues({EXACT: {}}, n_jobs=1)
    assert_matches_full_scan(batch, scan(new), new, BOTH)
    batch.find_issues(BOTH, reference_hashes=table, n_jobs=1)
    assert_matches_full_scan(batch, scan(old + new), new, BOTH)


@pytest.mark.usefixtures("set_plt_show")
def test_offline_references_in_report_and_visualize(tmp_path, capsys):
    # The largest set is entirely historical. It must not consume the plot limit.
    old = [
        str(copyfile(source, tmp_path / f"old_{i}.png"))
        for i, source in enumerate(paths(101, 101, 101, 142, 103))
    ]
    new = paths(236, 408, 417, 588, 591)
    full = scan(old + new)
    table = scan(old).info[NEAR]["hashes"]
    for file in old:
        Path(file).unlink()
    batch = scan(new, references=table)
    assert_matches_full_scan(batch, full, new, BOTH)
    try:
        batch.report()
        assert capsys.readouterr().out.count("Set: 0") == 2
        batch.visualize(issue_types=[EXACT, NEAR], num_images=1)
        assert capsys.readouterr().out.count("Set: 0") == 2
        batch.visualize(indices=batch.info[EXACT]["sets"][1])
        batch.visualize(indices=batch.info[EXACT]["sets"][0])
    finally:
        plt.close("all")
    assert batch.info[EXACT]["sets"] == [old[:3], [old[3], new[0]]]


def test_empty_references():
    files = paths(142, 236, 103, 408)
    full = scan(files)
    for empty in (pd.DataFrame(), full.info[NEAR]["hashes"].iloc[:0]):
        assert_matches_full_scan(scan(files, references=empty), full, files, BOTH)


@pytest.mark.parametrize("key,value", [("hash_type", "whash"), ("hash_size", 16)])
def test_incompatible_reference_settings(key, value):
    table = scan(paths(103)).info[NEAR]["hashes"]
    with pytest.raises(ValueError, match=key):
        scan(paths(408), {NEAR: {key: value}}, table)


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda t: t.to_dict(), "DataFrame"),
        (lambda t: t.drop(columns="md5"), "md5"),
        (lambda t: t.drop(columns="hash_size"), "hash_size"),
        (lambda t: t[["md5"]], "near_hash"),
        (lambda t: pd.concat([t, t]), "unique"),
        (lambda t: t.set_axis(paths(236, 408)), "overlap"),
        (lambda t: t.set_axis(["", "old"]), "IDs"),
        (lambda t: t.set_axis([None, "old"]), "IDs"),
        (lambda t: t.assign(md5="x" * 32), "md5"),
        (lambda t: t.assign(near_hash="00"), "near_hash"),
        (lambda t: t.assign(near_hash=None), "near_hash"),
        (lambda t: t.assign(hash_type=["phash", "dhash"]), "hash_type"),
        (
            lambda t: t.assign(hash_size=pd.array([8, pd.NA], dtype="Int64")),
            "hash_size",
        ),
    ],
)
def test_invalid_reference_table(change, match):
    table = scan(paths(103, 142)).info[NEAR]["hashes"]
    with pytest.raises(ValueError, match=match):
        scan(paths(236), references=change(table))


def test_integer_ids(torch_dataset):
    batch = Imagelab(torchvision_dataset=torch_dataset)
    batch.find_issues({EXACT: {}}, n_jobs=1)
    table = batch.info[EXACT]["hashes"].iloc[:1]
    with pytest.raises(ValueError, match="overlap"):
        batch.find_issues({EXACT: {}}, reference_hashes=table, n_jobs=1)
    batch.find_issues({EXACT: {}}, reference_hashes=table.set_axis([-1]), n_jobs=1)
    assert batch.info[EXACT]["sets"] == [[-1, 0]]
    assert batch.issues.index.tolist() == list(range(len(torch_dataset)))


@pytest.mark.parametrize(
    "checks,match",
    [
        ({"dark": {}}, "duplicate check"),
        ({EXACT: {"reference_hashes": pd.DataFrame()}}, "directly"),
        ({EXACT: {"hash_type": "phash"}}, "md5"),
        ({NEAR: {"hash_type": "unknown"}}, "hash_type"),
        ({NEAR: {"hash_size": True}}, "hash_size"),
        ({NEAR: {"hash_type": "whash", "hash_size": 3}}, "power of two"),
    ],
)
def test_invalid_check_parameters(checks, match):
    with pytest.raises(ValueError, match=match):
        scan(paths(103), checks, pd.DataFrame())
