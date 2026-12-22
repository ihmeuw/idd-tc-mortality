"""Tests for the IBTrACS deaths CSV resolver in ``predict.paths``.

The selection rule is tested on lists of names and the directory wrapper on a patched
listing, so no test touches the filesystem.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from idd_tc_mortality.predict.paths import (
    IBTRACS_DEATHS_DIR,
    latest_ibtracs_deaths_csv,
    newest_ibtracs_deaths_name,
)


def _name(stamp: str, suffix: str = "_sdi_isisland") -> str:
    return f"ibtracs_stage4b_pafs_admin0_with_deaths_PSH_{stamp}{suffix}.csv"


# What else sits in the upstream directory: year folders, earlier naming schemes, and the
# two intermediate variants of each revision. None of them may be picked.
DISTRACTORS = [
    "2024",
    "combined_ibtracs_with_deaths_20260516.csv",
    "ibtracs_stage4b_pafs_admin0_with_deaths_sdi_island_20260420.csv",
    _name("20261130", suffix=""),
    _name("20261130", suffix="_sdi"),
    _name("20270101", suffix="_sdi"),  # later stamp, but not the model-ready variant
]


@pytest.mark.parametrize(
    "stamps",
    [
        ["20260530", "20260603", "20260711", "20261105", "20261130"],
        ["20261130", "20260603", "20261105", "20260530", "20260711"],  # listing order is irrelevant
        ["20261130", "20260603"],
        ["20261130"],
    ],
)
def test_newest_name_is_the_latest_stamp(stamps):
    names = DISTRACTORS + [_name(s) for s in stamps]
    assert newest_ibtracs_deaths_name(names) == _name("20261130")


def test_newest_name_orders_across_years():
    assert newest_ibtracs_deaths_name([_name("20261130"), _name("20270102")]) == _name("20270102")


def test_newest_name_without_a_match_raises():
    with pytest.raises(FileNotFoundError, match="no IBTrACS deaths file"):
        newest_ibtracs_deaths_name(DISTRACTORS)


def test_newest_name_rejects_an_impossible_date():
    with pytest.raises(ValueError, match="invalid date stamp"):
        newest_ibtracs_deaths_name([_name("20261130"), _name("20261345")])


def test_latest_csv_returns_the_path_inside_the_directory(monkeypatch):
    listing = [_name("20260711"), "2024", _name("20261130"), _name("20261130", suffix="_sdi")]
    monkeypatch.setattr(Path, "iterdir", lambda self: iter([self / n for n in listing]))
    directory = Path("share") / "ibtracs_deaths"
    assert latest_ibtracs_deaths_csv(directory) == directory / _name("20261130")


def test_latest_csv_error_names_the_directory(monkeypatch):
    monkeypatch.setattr(Path, "iterdir", lambda self: iter([self / "2024"]))
    with pytest.raises(FileNotFoundError, match="ibtracs_deaths"):
        latest_ibtracs_deaths_csv(Path("share") / "ibtracs_deaths")


def test_default_directory_sits_beside_direct_risk():
    assert IBTRACS_DEATHS_DIR.parts[-2:] == ("data", "ibtracs_deaths")
