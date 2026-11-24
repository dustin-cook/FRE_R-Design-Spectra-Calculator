"""Tests for ``scripts/validate_grid.py``.

A validator nobody has watched fail is just a script that prints PASS. These
build a small but genuine database offline -- real cached hazard responses
replayed through the real builder -- run every check against it, and then
damage it in each of the ways that matter and confirm each one is caught.

The grid is four nodes around San Francisco so that a committed reference site
falls on one of them; that is what lets the golden check run without the
network.
"""

from pathlib import Path

import pandas as pd
import pytest

import scripts.validate_grid as validator
from frer.cache import load_entry
from frer.grid import (
    GRID_COLUMNS,
    VALUE_COLUMNS,
    GridSpec,
    build_grid,
    build_manifest,
)
from frer.params import DEFAULT_SITE_CLASSES
from frer.single import SD1_COLUMN, SDS_COLUMN

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "tests" / "usgs_cache"

VERSION = "ASCE 7-28"
NSHM = "2023"
SITE_CLASSES = list(DEFAULT_SITE_CLASSES)

# San Francisco CA: a usgs_160 site with committed cache for every class, whose
# coordinates land exactly on a 0.05-degree node.
SF_SITE_ID = 41
SF_LAT, SF_LON = 37.75, -122.40

# Written out rather than computed: SF_LON + 0.05 is -122.35000000000001,
# which is not the same number as the node named -122.35.
SPEC = GridSpec(
    lat_min=37.75,
    lat_max=37.80,
    lon_min=-122.40,
    lon_max=-122.35,
    step=0.05,
    name="sf_tiny",
)


@pytest.fixture(scope="module")
def database() -> pd.DataFrame:
    """A real four-node database, built offline from committed responses.

    The canned fetcher answers by site class, so the node at San Francisco's
    own coordinates gets San Francisco's own curves for every class and must
    reproduce its committed reference values. The other three nodes carry the
    same numbers, which is geographically meaningless but structurally sound --
    the geometry and the checks are what is under test.
    """
    by_vs30 = {
        float(vs30): load_entry(CACHE_DIR, SF_SITE_ID, site_class)["hazard_curves"][
            NSHM
        ]
        for site_class, vs30 in DEFAULT_SITE_CLASSES.items()
    }

    def fetch_hazard(nshm, lat, lon, vs30):
        return {"response": {"hazardCurves": by_vs30[float(vs30)]}}

    import tempfile

    with tempfile.TemporaryDirectory() as work:
        return build_grid(
            SPEC,
            SITE_CLASSES,
            VERSION,
            work_dir=Path(work),
            pause=0,
            fetch_hazard=fetch_hazard,
        )


@pytest.fixture
def manifest(database) -> dict:
    return build_manifest(SPEC, SITE_CLASSES, VERSION, database, built_at="now")


# --- the happy path --------------------------------------------------------


def test_a_sound_database_passes_every_check(database, manifest, capsys):
    """All three offline checks pass on a database built the normal way."""
    # Four nodes times every site class. Not spelled as a literal: the set of
    # classes is a project-wide decision (DEFAULT_SITE_CLASSES) and has grown
    # once already, which is not a reason for this test to fail.
    assert len(database) == len(SPEC) * len(SITE_CLASSES)
    validator.check_database(database, SPEC)
    validator.check_manifest(manifest, database, SPEC)
    validator.check_golden(database, SPEC)
    assert "FAIL" not in capsys.readouterr().out


def test_the_golden_check_reaches_the_reference_site(database, capsys):
    """The node at San Francisco is compared, not silently skipped."""
    validator.check_golden(database, SPEC)
    out = capsys.readouterr().out
    assert "San Francisco CA" in out
    assert "database vs committed reference" in out


# --- each way it should fail -----------------------------------------------


def test_a_tampered_value_is_caught(database):
    """The headline check: change a number, validation fails."""
    tampered = database.copy()
    tampered.loc[tampered.index[0], SDS_COLUMN] *= 1.10
    with pytest.raises(validator.ValidationError, match="tolerance"):
        validator.check_golden(tampered, SPEC)


def test_a_missing_row_is_caught(database):
    with pytest.raises(validator.ValidationError, match="rows, expected"):
        validator.check_database(database.iloc[:-1], SPEC)


def test_a_duplicated_node_is_caught(database):
    doubled = pd.concat([database, database.iloc[[0]]], ignore_index=True)
    with pytest.raises(validator.ValidationError, match="rows, expected"):
        validator.check_database(doubled, SPEC)


def test_a_nan_is_caught(database):
    broken = database.copy()
    broken.loc[broken.index[0], SD1_COLUMN] = float("nan")
    with pytest.raises(validator.ValidationError, match="NaN"):
        validator.check_database(broken, SPEC)


def test_a_non_positive_value_is_caught(database):
    broken = database.copy()
    broken.loc[broken.index[0], SDS_COLUMN] = 0.0
    with pytest.raises(validator.ValidationError, match="non-positive"):
        validator.check_database(broken, SPEC)


def test_a_node_off_the_grid_is_caught(database):
    """A row must sit on the graticule, not merely inside the bounding box."""
    broken = database.copy()
    broken.loc[broken.index[0], "lat"] = 37.77  # inside the box, off the grid
    with pytest.raises(validator.ValidationError, match="off the grid"):
        validator.check_database(broken, SPEC)


def test_an_implausible_ratio_is_caught(database):
    """FREr above DE is not necessarily wrong, but it must not pass silently."""
    broken = database.copy()
    broken[VALUE_COLUMNS[2]] = broken[VALUE_COLUMNS[0]] * 2.0
    with pytest.raises(validator.ValidationError, match="outside the expected"):
        validator.check_database(broken, SPEC)


def test_a_stale_calculator_version_is_caught(database, manifest):
    """A database built by older arithmetic must not pass as current."""
    stale = {**manifest, "calculator_version": "0.0.1-old"}
    with pytest.raises(validator.ValidationError, match="rebuild before trusting"):
        validator.check_manifest(stale, database, SPEC)


def test_a_manifest_describing_a_different_grid_is_caught(database, manifest):
    wrong = {**manifest, "grid": {**manifest["grid"], "step": 0.10}}
    with pytest.raises(validator.ValidationError, match="manifest grid step"):
        validator.check_manifest(wrong, database, SPEC)


def test_a_wrong_vs30_is_caught(database, manifest):
    """Class D at the retired 265 rather than the 260 the code now sends."""
    wrong = {**manifest, "site_classes": {**manifest["site_classes"], "D": 265}}
    with pytest.raises(validator.ValidationError, match="vs30 265"):
        validator.check_manifest(wrong, database, SPEC)


# --- the committed cache tripwire ------------------------------------------


def test_cache_check_passes_on_a_clean_tree(capsys):
    """The real check, against the real repository.

    Skipped rather than failed while the cache is legitimately mid-refresh:
    the premise in the name is the precondition, and a deliberate `frer pull`
    makes it untrue for as long as the pull takes. The failing branch is
    covered by the monkeypatched test below, which does not depend on the
    state of the working tree, so neither direction goes unchecked.
    """
    try:
        validator.check_cache_untouched()
    except validator.ValidationError as dirty:
        pytest.skip(f"cache is mid-refresh, so the premise does not hold: {dirty}")
    assert "PASS" in capsys.readouterr().out


def test_cache_check_fails_when_git_reports_a_change(monkeypatch):
    """A modified fixture must stop validation, not just colour the output."""

    class Dirty:
        stdout = " M tests/usgs_cache/site0041_BC.json\n"

    monkeypatch.setattr(validator.subprocess, "run", lambda *a, **k: Dirty())
    with pytest.raises(validator.ValidationError, match="never be written to"):
        validator.check_cache_untouched()


def test_grid_columns_are_what_the_validator_expects():
    """Guards against the schema drifting away from the checks."""
    assert validator.GRID_COLUMNS == GRID_COLUMNS


# --- declared refusals ------------------------------------------------------


def test_a_declared_refusal_is_accepted(database, manifest):
    """A pair the service refuses may be absent -- if the manifest says so."""
    refused = [
        {
            "lat": float(database.iloc[0]["lat"]),
            "lon": float(database.iloc[0]["lon"]),
            "site_class": database.iloc[0]["site_class"],
            "error": "USGSApiError: hazard call status: error",
        }
    ]
    short = database.iloc[1:]
    validator.check_database(short, SPEC, refused)
    validator.check_manifest({**manifest, "rows": len(short)}, short, SPEC)


def test_an_undeclared_gap_is_still_caught_when_others_are_declared(database):
    """Declaring one refusal must not excuse a second, undeclared, gap."""
    refused = [
        {
            "lat": float(database.iloc[0]["lat"]),
            "lon": float(database.iloc[0]["lon"]),
            "site_class": database.iloc[0]["site_class"],
            "error": "USGSApiError: hazard call status: error",
        }
    ]
    with pytest.raises(validator.ValidationError, match="rows, expected"):
        validator.check_database(database.iloc[2:], SPEC, refused)


def test_a_declared_pair_that_is_present_is_caught(database):
    """A manifest cannot shrink the expected count while the row is still there."""
    refused = [
        {
            "lat": float(database.iloc[0]["lat"]),
            "lon": float(database.iloc[0]["lon"]),
            "site_class": database.iloc[0]["site_class"],
            "error": "USGSApiError: hazard call status: error",
        }
    ]
    with pytest.raises(validator.ValidationError, match="rows, expected"):
        validator.check_database(database, SPEC, refused)


def test_a_node_absent_for_one_class_only_must_still_appear(database):
    """Refused for one class, a node keeps its other rows and stays on the grid."""
    first = database.iloc[0]
    refused = [
        {
            "lat": float(first["lat"]),
            "lon": float(first["lon"]),
            "site_class": site_class,
            "error": "USGSApiError: hazard call status: error",
        }
        for site_class in SITE_CLASSES
    ]
    # All four classes declared refused, so the node may vanish entirely.
    at_node = (database["lat"] == first["lat"]) & (database["lon"] == first["lon"])
    validator.check_database(database[~at_node], SPEC, refused)

    # But declaring only one class does not license removing all four rows.
    with pytest.raises(validator.ValidationError, match="rows, expected"):
        validator.check_database(database[~at_node], SPEC, refused[:1])


# --- the coastline's provenance ---------------------------------------------


def test_a_manifest_built_against_a_different_coastline_is_caught(database, manifest):
    """A map clipped to one shoreline, from a database built against another."""
    wrong = {**manifest, "coastline": "some_other_coastline"}
    with pytest.raises(validator.ValidationError, match="code uses"):
        validator.check_manifest(wrong, database, SPEC)


def test_a_changed_coastline_file_is_caught(database, manifest):
    """Re-vendoring moves where the map is clipped; that must not pass silently."""
    spec = GridSpec(
        lat_min=SPEC.lat_min,
        lat_max=SPEC.lat_max,
        lon_min=SPEC.lon_min,
        lon_max=SPEC.lon_max,
        step=SPEC.step,
        name=SPEC.name,
        coastline="bay_area_land",
    )
    built = {
        **manifest,
        "coastline": "bay_area_land",
        "coastline_sha256": "0" * 64,
    }
    with pytest.raises(validator.ValidationError, match="no longer clip"):
        validator.check_manifest(built, database, spec)


# --- a database built with fewer site classes than the code now defaults to ---
#
# This is the case that got past the suite on 2026-11-20. DEFAULT_SITE_CLASSES
# grew from four classes to six, and the validator computed its expected row
# count from that set, so it demanded six classes of a database built with
# four and failed a perfectly sound grid. A database is a record of what was
# built; the code's current default has no authority over it.


def _fewer_classes(database):
    """``(subset of the database, its own manifest, the classes it covers)``."""
    kept = SITE_CLASSES[:-2]
    assert len(kept) >= 1 and len(kept) < len(SITE_CLASSES)
    subset = database[database["site_class"].isin(kept)].reset_index(drop=True)
    return subset, build_manifest(SPEC, kept, VERSION, subset, built_at="now"), kept


def test_a_database_with_fewer_classes_passes_against_its_own_manifest(database):
    """Checked against what it declares, a narrower database is still sound."""
    subset, subset_manifest, kept = _fewer_classes(database)

    assert validator.declared_classes(subset_manifest) == kept
    # The call the bug was in: no exception, and the row count adds up.
    validator.check_database(
        subset, SPEC, [], validator.declared_classes(subset_manifest)
    )
    assert len(subset) == len(SPEC) * len(kept)


def test_the_code_default_does_not_decide_what_a_database_must_hold(database):
    """Checked against the current default set instead, it would fail.

    Spelled out so the regression is visible: this is exactly what the
    validator used to do, and it is why the fix is to read the manifest.
    """
    subset, _subset_manifest, _kept = _fewer_classes(database)

    with pytest.raises(validator.ValidationError, match="rows, expected"):
        validator.check_database(subset, SPEC, [], SITE_CLASSES)


def test_a_database_that_contradicts_its_manifest_is_caught(database):
    """Right number of rows, wrong classes in them: still a failure."""
    subset, _subset_manifest, kept = _fewer_classes(database)
    # Relabel one class as another the manifest does not declare. The row
    # count still matches, so only comparing the class sets catches this.
    mislabelled = subset.copy()
    mislabelled.loc[mislabelled["site_class"] == kept[0], "site_class"] = SITE_CLASSES[
        -1
    ]

    with pytest.raises(validator.ValidationError, match="manifest declares"):
        validator.check_database(mislabelled, SPEC, [], kept)


def test_declared_classes_falls_back_for_a_manifest_without_them():
    """An old manifest that predates the field gets the code's default set."""
    assert validator.declared_classes({}) == SITE_CLASSES
    assert validator.declared_classes(None) == SITE_CLASSES


# --- the multi-grid sweep --------------------------------------------------
#
# main() grew a loop when a second and third grid were registered, and the
# choice it encodes is worth pinning: a grid asked for by name must exist,
# while one merely reached by the default sweep may not have been built yet.
# Get that backwards and the script is either red for days (and so ignored)
# or silent about a database that should have been there.


def test_naming_an_unbuilt_grid_fails(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(validator, "DATA_DIR", tmp_path / "empty")
    assert validator.main(["--grid", "bay_area"]) == 1
    out = capsys.readouterr().out
    assert "not built" in out
    assert "--grid bay_area" in out, "the hint should name the grid to build"


def test_the_default_sweep_tolerates_unbuilt_grids(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(validator, "DATA_DIR", tmp_path / "empty")
    assert validator.main([]) == 0
    out = capsys.readouterr().out
    for name in validator.GRIDS:
        assert name in out, f"the sweep should have reached {name}"
    assert "Not built yet" in out


def test_the_sweep_visits_every_registered_grid(monkeypatch):
    seen = []

    def spy(spec, args):
        seen.append(spec.name)
        return "pass"

    monkeypatch.setattr(validator, "validate_one", spy)
    monkeypatch.setattr(validator, "check_cache_untouched", lambda: None)
    assert validator.main([]) == 0
    assert sorted(seen) == sorted(validator.GRIDS)


def test_a_failing_grid_fails_the_sweep(monkeypatch):
    monkeypatch.setattr(validator, "validate_one", lambda spec, args: "fail")
    monkeypatch.setattr(validator, "check_cache_untouched", lambda: None)
    assert validator.main([]) == 1


def test_a_modified_cache_fails_before_any_grid_is_read(monkeypatch):
    """The cache is shared, so it is checked once and first."""
    reached = []

    def boom():
        raise validator.ValidationError("cache differs")

    monkeypatch.setattr(validator, "check_cache_untouched", boom)
    monkeypatch.setattr(
        validator, "validate_one", lambda spec, args: reached.append(spec.name)
    )
    assert validator.main([]) == 1
    assert reached == [], "no grid should be read when the shared input is suspect"
