import copyreg
import operator
import os
import pickle
import subprocess
from collections import OrderedDict, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fsspec.spec import make_instance
from pandas.testing import assert_frame_equal, assert_series_equal
from PIL import Image

import cleanvision
from cleanvision.utils.serialize import OBJECT_FILENAME, RestrictedUnpickler

# To ensure backwards compatibility
from cleanvision.imagelab import Imagelab


class TestImagelabSaveLoad:
    def test_save(self, generate_local_dataset, tmp_path):
        imagelab = Imagelab(data_path=generate_local_dataset)
        save_folder = tmp_path / "T_save_folder/"
        imagelab.save(save_folder)
        assert os.path.exists(save_folder / "imagelab.pkl")
        assert os.path.exists(save_folder / "issues.csv")
        assert os.path.exists(save_folder / "issue_summary.csv")

    @pytest.mark.parametrize(
        "force",
        [True, False],
        ids=["overwrite", "do not overwrite"],
    )
    def test_force_save(self, generate_local_dataset, tmp_path, force):
        save_folder = tmp_path / "T_save_folder/"
        save_folder.mkdir()
        imagelab = Imagelab(data_path=generate_local_dataset)
        if force:
            imagelab.save(save_folder, force=force)
            assert os.path.exists(save_folder / "imagelab.pkl")
            assert os.path.exists(save_folder / "issues.csv")
            assert os.path.exists(save_folder / "issue_summary.csv")
        else:
            with pytest.raises(FileExistsError):
                imagelab.save(save_folder, force=force)

    def test_load(self, generate_local_dataset, tmp_path):
        imagelab = Imagelab(data_path=generate_local_dataset)
        imagelab.find_issues()

        save_folder = tmp_path / "T_save_folder/"
        imagelab.save(save_folder)

        loaded_imagelab = Imagelab.load(save_folder)
        assert loaded_imagelab is not None
        assert_frame_equal(loaded_imagelab.issues, imagelab.issues)
        assert_frame_equal(loaded_imagelab.issue_summary, imagelab.issue_summary)
        self.compare_dict(loaded_imagelab.info, imagelab.info)

    def compare_dict(self, a, b):
        assert len(a) == len(b)
        for k, v in a.items():
            print(k)
            assert k in b
            if isinstance(v, dict):
                self.compare_dict(v, b[k])
            elif isinstance(v, pd.DataFrame):
                assert_frame_equal(v, b[k])
            elif isinstance(v, pd.Series):
                assert_series_equal(v, b[k])
            else:
                assert v == b[k]

    def test_load_file_does_not_exist(self, generate_local_dataset, tmp_path):
        save_folder = tmp_path / "T_save_folder/"
        with pytest.raises(ValueError):
            Imagelab.load(save_folder)

    def test_warning_raised_on_diff_version(
        self, generate_local_dataset, tmp_path, monkeypatch
    ):
        save_folder = tmp_path / "T_save_folder/"
        imagelab = Imagelab(data_path=generate_local_dataset)
        imagelab.save(save_folder)

        monkeypatch.setattr(cleanvision, "__version__", "dummy")

        with pytest.warns(UserWarning) as record:
            imagelab.load(save_folder)

        warning_message = record[0].message.args[0]
        assert (
            "Saved Imagelab was created using different version of cleanvision"
            in warning_message
        )

    @pytest.mark.parametrize("path_type", [str, Path])
    def test_local_audit_with_metadata(self, tmp_path, path_type):
        images = tmp_path / "images"
        images.mkdir()
        # Two identical files and a visually similar, distinct image.
        for i, value in enumerate([100, 100, 101]):
            Image.new("L", (64, 64), value).save(images / f"{i}.png")
        Image.new("RGB", (96, 80), "red").save(images / "color.png")
        lab = Imagelab(data_path=path_type(images))
        lab.find_issues(n_jobs=1)
        assert set(lab.issue_summary["issue_type"]) == {
            "exact_duplicates",
            "near_duplicates",
            "dark",
            "light",
            "blurry",
            "low_information",
            "odd_aspect_ratio",
            "odd_size",
            "grayscale",
        }
        assert lab.info["exact_duplicates"]["sets"]
        assert lab.info["near_duplicates"]["sets"]
        lab._meta = OrderedDict(
            source=images,
            groups=defaultdict(list, train=[1, 2]),
            weights=np.array([0.5, 0.75], dtype=np.float32),
            frame=pd.DataFrame(
                {
                    "label": pd.Categorical(["a", "b"]),
                    "count": pd.array([4, None], dtype="Int64"),
                },
                index=pd.MultiIndex.from_tuples(
                    [("a", 3), ("b", 7)], names=["label", "id"]
                ),
            ),
            dates=pd.DataFrame(
                {"tag": pd.array(["x", "y"], dtype="string")},
                index=pd.date_range("2024-01-01", periods=2, name="time"),
            ),
        )
        folder = path_type(tmp_path / "audit")
        lab.save(folder)
        loaded = Imagelab.load(folder)
        assert_frame_equal(loaded.issues, lab.issues)
        assert_frame_equal(loaded.issue_summary, lab.issue_summary)
        self.compare_dict(loaded.info, lab.info)
        assert loaded._meta["source"] == images
        assert loaded._meta["groups"] == lab._meta["groups"]
        np.testing.assert_array_equal(loaded._meta["weights"], lab._meta["weights"])
        for key in ("frame", "dates"):
            assert_frame_equal(loaded._meta[key], lab._meta[key])
        assert loaded._dataset[loaded._dataset.index[0]].size == (64, 64)


class _Gadget:
    def __init__(self, target, *args):
        self.target = target
        self.args = args

    def __reduce__(self):
        return self.target, self.args


@pytest.mark.parametrize(
    "target",
    [
        os.system,
        subprocess.Popen,
        eval,
        exec,
        getattr,
        __import__,
        compile,
        open,
        operator.attrgetter,
        pickle.loads,
        np.load,
        pd.read_pickle,
    ],
)
def test_reject_disallowed_reducer_before_call(tmp_path, target):
    # No command or expression is supplied. Calling any target would fail
    # differently from refusing its global during lookup.
    (tmp_path / OBJECT_FILENAME).write_bytes(pickle.dumps(_Gadget(target)))
    with pytest.raises(pickle.UnpicklingError) as exc:
        Imagelab.load(tmp_path)
    assert str(exc.value) == (
        f"Disallowed global in saved Imagelab audit: {target.__module__}.{target.__name__}"
    )


def _write_marker(path):
    path.touch()


def test_reject_nested_reducer_without_side_effects(generate_local_dataset, tmp_path):
    lab = Imagelab(data_path=generate_local_dataset)
    folder = tmp_path / "audit"
    lab.save(folder)
    marker = tmp_path / "unexpected"
    # Inject into an otherwise genuine object without invoking save's deepcopy.
    lab._meta = _Gadget(_write_marker, marker)
    (folder / OBJECT_FILENAME).write_bytes(pickle.dumps(lab))
    with pytest.raises(
        pickle.UnpicklingError, match="Disallowed global.*_write_marker"
    ):
        Imagelab.load(folder)
    assert not marker.exists()


def test_reject_unexpected_filesystem_factory(tmp_path):
    obj = _Gadget(make_instance, list, (), {})
    (tmp_path / OBJECT_FILENAME).write_bytes(pickle.dumps(obj))
    with pytest.raises(pickle.UnpicklingError, match="local filesystem"):
        Imagelab.load(tmp_path)


@pytest.mark.parametrize(
    "opcode, width", [(pickle.EXT1, 1), (pickle.EXT2, 2), (pickle.EXT4, 4)]
)
def test_reject_cached_pickle_extensions(tmp_path, monkeypatch, opcode, width):
    monkeypatch.setitem(copyreg._extension_cache, 42, _write_marker)
    data = (
        pickle.PROTO + b"\x04" + opcode + (42).to_bytes(width, "little") + pickle.STOP
    )
    (tmp_path / OBJECT_FILENAME).write_bytes(data)
    with pytest.raises(pickle.UnpicklingError, match="extensions"):
        Imagelab.load(tmp_path)


def test_reject_unexpected_root_before_reading_csv(tmp_path):
    (tmp_path / OBJECT_FILENAME).write_bytes(pickle.dumps({"data": 1}))
    with pytest.raises(pickle.UnpicklingError, match="Expected an Imagelab"):
        Imagelab.load(tmp_path)


@pytest.mark.parametrize("data", [b"invalid", pickle.dumps(None) + pickle.dumps(None)])
def test_reject_malformed_or_concatenated_pickles(tmp_path, data):
    (tmp_path / OBJECT_FILENAME).write_bytes(data)
    with pytest.raises(pickle.UnpicklingError):
        Imagelab.load(tmp_path)


def test_reject_non_data_globals_from_cleanvision(tmp_path):
    (tmp_path / OBJECT_FILENAME).write_bytes(pickle.dumps(cleanvision.get_version))
    with pytest.raises(pickle.UnpicklingError, match="Disallowed global.*get_version"):
        Imagelab.load(tmp_path)


@pytest.mark.parametrize(
    "module, name",
    [
        ("numeric", "_frombuffer"),
        ("multiarray", "_reconstruct"),
        ("multiarray", "scalar"),
    ],
)
def test_numpy_reconstruction_aliases(module, name):
    def resolve(core):
        data = f"cnumpy.{core}.{module}\n{name}\n.".encode("ascii")
        return RestrictedUnpickler(BytesIO(data)).load()

    assert resolve("core") is resolve("_core")
