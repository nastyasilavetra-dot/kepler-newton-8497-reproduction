from __future__ import annotations

import hashlib
import importlib
import json
import os
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest


def _data_module():
    return importlib.import_module("kepler_newton_repro.k3_data")


def test_safe_parser_returns_immutable_float64_table_in_pinned_order() -> None:
    module = _data_module()
    source = b"""# generated fixture
orbital_params = [
    {'e': 0.1, 'a': 2, 'b': 3.0, 'c': 4.0, 'average_radius': 5.0,
     'LRL_x': -6.0, 'LRL_y': 7.0, 'LRL_magnitude': 8.0,
     'LRL_angle': 9.0, 'n_x': 10.0, 'n_y': 11.0},
    {'e': 1.1, 'a': 12.0, 'b': 13.0, 'c': 14.0, 'average_radius': 15.0,
     'LRL_x': 16.0, 'LRL_y': 17.0, 'LRL_magnitude': 18.0,
     'LRL_angle': 19.0, 'n_x': 20.0, 'n_y': 21.0},
]
"""

    table = module.parse_orbital_params_bytes(source)

    assert table.keys == (
        "e",
        "a",
        "b",
        "c",
        "average_radius",
        "LRL_x",
        "LRL_y",
        "LRL_magnitude",
        "LRL_angle",
        "n_x",
        "n_y",
    )
    assert table.keys == module.ORBITAL_PARAMETER_KEYS
    assert table.values.dtype == np.dtype(np.float64)
    assert table.values.shape == (2, 11)
    assert table.values[0].tolist() == [
        0.1,
        2.0,
        3.0,
        4.0,
        5.0,
        -6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        11.0,
    ]
    assert table.values[1].tolist() == [
        1.1,
        12.0,
        13.0,
        14.0,
        15.0,
        16.0,
        17.0,
        18.0,
        19.0,
        20.0,
        21.0,
    ]
    assert table.values.flags.writeable is False


def _valid_row_literal(*, e_value: str = "0.1") -> str:
    return (
        "{'e': " + e_value + ", 'a': 2.0, 'b': 3.0, 'c': 4.0, 'average_radius': 5.0, "
        "'LRL_x': 6.0, 'LRL_y': 7.0, 'LRL_magnitude': 8.0, "
        "'LRL_angle': 9.0, 'n_x': 10.0, 'n_y': 11.0}"
    )


def test_parser_rejects_code_payloads_without_executing_them(tmp_path: Path) -> None:
    module = _data_module()
    marker = tmp_path / "payload-ran"
    payloads = (
        b"import os\norbital_params = []\n",
        (
            "orbital_params = __import__('pathlib').Path("
            + repr(str(marker))
            + ").write_text('executed')\n"
        ).encode(),
        b"orbital_params = []\nother = 1\n",
        b"holder.orbital_params = []\n",
        b"orbital_params = other = []\n",
    )

    for payload in payloads:
        with pytest.raises(module.K3DataError):
            module.parse_orbital_params_bytes(payload)

    assert not marker.exists()


def test_parser_rejects_oversized_and_pathologically_nested_source() -> None:
    module = _data_module()

    pathological = b"orbital_params = " + (b"+" * 10_000) + b"1\n"
    oversized = b"#" * (module.MAX_ORBITAL_SOURCE_BYTES + 1)

    for payload in (pathological, oversized):
        with pytest.raises(module.K3DataError):
            module.parse_orbital_params_bytes(payload)


@pytest.mark.parametrize(
    "source",
    [
        "orbital_params = [{'e': 0.1}]\n",
        (
            "orbital_params = ["
            "{'e': 0.1, 'e': 0.2, 'a': 2.0, 'b': 3.0, 'c': 4.0, "
            "'average_radius': 5.0, 'LRL_x': 6.0, 'LRL_y': 7.0, "
            "'LRL_magnitude': 8.0, 'LRL_angle': 9.0, 'n_x': 10.0, 'n_y': 11.0}"
            "]\n"
        ),
        (
            "orbital_params = ["
            "{'a': 2.0, 'e': 0.1, 'b': 3.0, 'c': 4.0, "
            "'average_radius': 5.0, 'LRL_x': 6.0, 'LRL_y': 7.0, "
            "'LRL_magnitude': 8.0, 'LRL_angle': 9.0, 'n_x': 10.0, 'n_y': 11.0}"
            "]\n"
        ),
        "orbital_params = [" + _valid_row_literal(e_value="True") + "]\n",
        "orbital_params = [" + _valid_row_literal(e_value="'0.1'") + "]\n",
        "orbital_params = [" + _valid_row_literal(e_value="1e309") + "]\n",
        "orbital_params = [1]\n",
        "orbital_params = ()\n",
    ],
    ids=(
        "missing-keys",
        "duplicate-key",
        "wrong-key-order",
        "bool-value",
        "string-value",
        "nonfinite-value",
        "non-dict-row",
        "non-list-table",
    ),
)
def test_parser_rejects_malformed_rows(source: str) -> None:
    module = _data_module()

    with pytest.raises(module.K3DataError):
        module.parse_orbital_params_bytes(source.encode())


def test_expected_full_k3_dataset_has_exact_sorted_seven_file_set() -> None:
    module = _data_module()

    assert module.expected_dataset_filenames(2) == (
        "euler_error_chunk_000000.pt",
        "euler_error_chunk_000001.pt",
        "metadata.pt",
        "orbital_params_chunk_000000.py",
        "orbital_params_chunk_000001.py",
        "trajectories_chunk_000000.pt",
        "trajectories_chunk_000001.pt",
    )


def _write_complete_dataset(root: Path, *, chunk_count: int = 2) -> None:
    module = _data_module()
    root.mkdir()
    for index, name in enumerate(module.expected_dataset_filenames(chunk_count)):
        (root / name).write_bytes(f"{index}:{name}\n".encode())


def test_manifest_is_deterministic_sorted_and_hashes_canonical_metadata(
    tmp_path: Path,
) -> None:
    module = _data_module()
    dataset = tmp_path / "data_cv"
    _write_complete_dataset(dataset)

    first = module.build_dataset_manifest(dataset, chunk_count=2)
    second = module.build_dataset_manifest(dataset, chunk_count=2)

    assert first == second
    assert first.schema_version == 1
    assert first.chunk_count == 2
    assert first.file_count == 7
    assert first.total_size_bytes == sum(
        path.stat().st_size for path in dataset.iterdir()
    )
    assert tuple(
        entry.path for entry in first.files
    ) == module.expected_dataset_filenames(2)
    for entry in first.files:
        content = (dataset / entry.path).read_bytes()
        assert entry.size_bytes == len(content)
        assert entry.sha256 == hashlib.sha256(content).hexdigest()

    metadata_bytes = first.canonical_metadata_bytes()
    metadata = json.loads(metadata_bytes)
    assert metadata["files"] == [entry.to_dict() for entry in first.files]
    assert "aggregate_sha256" not in metadata
    assert first.aggregate_sha256 == hashlib.sha256(metadata_bytes).hexdigest()
    assert first.to_dict() == {**metadata, "aggregate_sha256": first.aggregate_sha256}
    with pytest.raises(FrozenInstanceError):
        first.chunk_count = 3


def test_manifest_dataclasses_reject_forged_identity_fields(tmp_path: Path) -> None:
    module = _data_module()
    dataset = tmp_path / "data_cv"
    _write_complete_dataset(dataset)
    manifest = module.build_dataset_manifest(dataset, chunk_count=2)
    entry = manifest.files[0]

    entry_mutations = (
        {"path": "../escape.pt"},
        {"size_bytes": True},
        {"size_bytes": -1},
        {"sha256": "not-a-digest"},
    )
    for mutation in entry_mutations:
        with pytest.raises(module.K3DataError):
            replace(entry, **mutation)

    mutations = (
        {"schema_version": True},
        {"chunk_count": 0},
        {"file_count": 0},
        {"total_size_bytes": -1},
        {"files": ()},
        {"aggregate_sha256": "not-a-digest"},
    )
    for mutation in mutations:
        with pytest.raises(module.K3DataError):
            replace(manifest, **mutation)


def test_manifest_digest_changes_when_dataset_bytes_change(tmp_path: Path) -> None:
    module = _data_module()
    dataset = tmp_path / "data_cv"
    _write_complete_dataset(dataset)
    before = module.build_dataset_manifest(dataset, chunk_count=2)

    mutated_path = dataset / "trajectories_chunk_000001.pt"
    mutated_path.write_bytes(mutated_path.read_bytes() + b"mutation")
    after = module.build_dataset_manifest(dataset, chunk_count=2)

    assert after.aggregate_sha256 != before.aggregate_sha256
    before_entry = next(
        entry for entry in before.files if entry.path == mutated_path.name
    )
    after_entry = next(
        entry for entry in after.files if entry.path == mutated_path.name
    )
    assert after_entry.size_bytes != before_entry.size_bytes
    assert after_entry.sha256 != before_entry.sha256


def test_manifest_rejects_missing_and_extra_files(tmp_path: Path) -> None:
    module = _data_module()
    missing = tmp_path / "missing"
    _write_complete_dataset(missing)
    (missing / "metadata.pt").unlink()
    with pytest.raises(module.K3DataError, match="file set mismatch.*missing"):
        module.build_dataset_manifest(missing, chunk_count=2)

    extra = tmp_path / "extra"
    _write_complete_dataset(extra)
    (extra / "unexpected.pt").write_bytes(b"unexpected")
    with pytest.raises(module.K3DataError, match="file set mismatch.*extra"):
        module.build_dataset_manifest(extra, chunk_count=2)


def test_manifest_rejects_symlinks_and_nonregular_entries(tmp_path: Path) -> None:
    module = _data_module()
    symlink_dataset = tmp_path / "symlink"
    _write_complete_dataset(symlink_dataset)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside")
    linked = symlink_dataset / "metadata.pt"
    linked.unlink()
    try:
        linked.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(module.K3DataError, match="symlink"):
        module.build_dataset_manifest(symlink_dataset, chunk_count=2)

    nonregular_dataset = tmp_path / "nonregular"
    _write_complete_dataset(nonregular_dataset)
    nonregular = nonregular_dataset / "metadata.pt"
    nonregular.unlink()
    nonregular.mkdir()
    with pytest.raises(module.K3DataError, match="not a regular file"):
        module.build_dataset_manifest(nonregular_dataset, chunk_count=2)


def test_manifest_rejects_unsafe_entry_names(tmp_path: Path) -> None:
    module = _data_module()
    dataset = tmp_path / "data_cv"
    _write_complete_dataset(dataset)
    (dataset / "unsafe\\name").write_bytes(b"unsafe")

    with pytest.raises(module.K3DataError, match="unsafe dataset entry name"):
        module.build_dataset_manifest(dataset, chunk_count=2)


def test_manifest_pins_directory_descriptor_across_ancestor_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _data_module()
    live_parent = tmp_path / "live-parent"
    live_parent.mkdir()
    dataset = live_parent / "data_cv"
    _write_complete_dataset(dataset)
    original_bytes = {
        name: (dataset / name).read_bytes()
        for name in module.expected_dataset_filenames(2)
    }

    replacement_parent = tmp_path / "replacement-parent"
    replacement_parent.mkdir()
    replacement_dataset = replacement_parent / "data_cv"
    _write_complete_dataset(replacement_dataset)
    for path in replacement_dataset.iterdir():
        path.write_bytes(b"replacement:" + path.read_bytes())

    displaced_parent = tmp_path / "displaced-parent"
    original_hash = module._hash_regular_file
    swapped = False

    def hash_after_swap(directory_fd: int, relative_path: str):
        nonlocal swapped
        if not swapped:
            live_parent.rename(displaced_parent)
            replacement_parent.rename(live_parent)
            swapped = True
        return original_hash(directory_fd, relative_path)

    monkeypatch.setattr(module, "_hash_regular_file", hash_after_swap)
    manifest = module.build_dataset_manifest(dataset, chunk_count=2)

    assert swapped is True
    for entry in manifest.files:
        assert entry.sha256 == hashlib.sha256(original_bytes[entry.path]).hexdigest()


def test_manifest_rejects_file_change_during_manifest_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _data_module()
    dataset = tmp_path / "data_cv"
    _write_complete_dataset(dataset)
    original_hash = module._hash_regular_file
    changed = False

    def hash_then_change(directory_fd: int, relative_path: str):
        nonlocal changed
        result = original_hash(directory_fd, relative_path)
        if not changed:
            file_fd = os.open(
                relative_path,
                os.O_WRONLY | os.O_APPEND,
                dir_fd=directory_fd,
            )
            try:
                os.write(file_fd, b"changed-after-hash")
            finally:
                os.close(file_fd)
            changed = True
        return result

    monkeypatch.setattr(module, "_hash_regular_file", hash_then_change)

    with pytest.raises(module.K3DataError, match="changed"):
        module.build_dataset_manifest(dataset, chunk_count=2)
