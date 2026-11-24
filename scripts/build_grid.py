"""Build the gridded design-value database (deliberate, like update_fixtures).

Calculates FREr and DE design values on a regular grid and writes
``data/grid/<grid>_<version>.csv.gz`` plus a manifest. Which grid is built is
chosen with ``--grid``, from the registry in :data:`frer.grid.GRIDS`; each one
carries its own extent and its own vendored coastline. Every node goes through
the same ``frer.single`` pair the batch workflow and the benchmark use, so this
adds data to a validated pipeline rather than a second implementation of it.

The Bay Area build is 4,060 hazard calls: 1,015 nodes x 4 site classes. At
the default 10-60 s spacing, plus the time the service itself takes, that is
roughly 48 hours. It appends each node to a ledger before making the next call,
so an interrupted run resumes where it stopped -- re-running the same command
is all it takes.

    python scripts/build_grid.py --dry-run-from-cache  # no network; prove it first
    python scripts/build_grid.py                       # every grid not yet built
    python scripts/build_grid.py --grid seattle        # just this one
    python scripts/build_grid.py --grid la --limit 20  # a short live sample

By default it works through every grid in the registry, skipping any whose
database already exists and matches its spec, so one command on a fresh
machine builds whatever is outstanding and leaves the rest alone. A grid is
treated as outstanding when its database is missing *or* no longer describes
the spec it was built from -- an extent that has moved needs rebuilding, and
silently skipping it because a file happens to exist is how a stale database
survives.

``--dry-run-from-cache`` is the one to run first. It rebuilds the validation
sites from the committed ``tests/usgs_cache`` and compares against the
committed reference values, with no API call, so a wiring error shows up in
seconds rather than a day and a half in.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from frer.grid import (
    COORD_DECIMALS,
    GRID_SITE_CLASSES,
    GRIDS,
    VALUE_COLUMNS,
    build_grid,
    build_manifest,
    load_manifest,
    preflight,
    relative_differences,
    rows_from_cache,
    sort_grid,
    worst_differences,
    write_grid,
    write_manifest,
)
from frer.single import rename_legacy_spectral_columns
from frer.sites import SITE_SET, load_sites
from frer.usgs_api import PAUSE_RANGE

REPO_ROOT = Path(__file__).resolve().parent.parent
SITES_CSV = REPO_ROOT / "sites.csv"
FROZEN_CACHE = REPO_ROOT / "tests" / "usgs_cache"
REFERENCE_SET = SITE_SET
DATA_DIR = REPO_ROOT / "data" / "grid"
WORK_DIR = REPO_ROOT / "results" / "grid_cache"

VERSION = "ASCE 7-28"
SITE_CLASSES = list(GRID_SITE_CLASSES)

# The benchmark's tolerance (see tests/test_single.py). The dry run should come
# in far under it -- it recomputes from the same cache the references were made
# from -- so anything approaching this is a wiring error, not rounding.
RTOL = 0.02

# The hazard service refuses the occasional individual coordinate: HTTP 200 with
# `status: error`, returned in a tenth of a second, reproducibly, while all eight
# of that point's neighbours compute normally. (37.75, -122.80) is one such point
# inside this grid. Those are not worth throwing a day-long build away for, but
# they do have to be declared rather than quietly tolerated -- so a shortfall is
# accepted only when every missing pair was refused in this run, and only up to
# this many. Beyond it, something systematic is wrong and the build should stop.
MAX_REFUSED = 25


def validation_sites(spec) -> pd.DataFrame:
    """Reference-set sites that fall inside the grid and land on its nodes.

    Only exact nodes are useful here: a site between nodes would fold
    interpolation error into a comparison meant to isolate the arithmetic.
    """
    sites = load_sites(SITES_CSV)
    inside = sites[
        sites["lat"].between(spec.lat_min, spec.lat_max)
        & sites["lon"].between(spec.lon_min, spec.lon_max)
    ]
    on_node = inside[
        inside["lat"].apply(lambda v: any(abs(v - lat) < 1e-9 for lat in spec.lats))
        & inside["lon"].apply(lambda v: any(abs(v - lon) < 1e-9 for lon in spec.lons))
    ]
    return on_node.reset_index(drop=True)


def reference_values(version: str) -> pd.DataFrame:
    """The committed reference rows, with legacy column names normalised."""
    path = REPO_ROOT / "tests" / REFERENCE_SET / version / "frer_design_vals.csv"
    return rename_legacy_spectral_columns(pd.read_csv(path))


def refused_rows(spec, site_classes, table, failures) -> list[dict]:
    """The missing (node, class) pairs, each explained by a refusal in this run.

    A pair counts only if it is genuinely absent *and* the service refused it.
    An interrupted run, whose rows are missing because they were never
    attempted, therefore still fails the completeness check rather than
    presenting its gaps as the service's fault.
    """

    def key(lat, lon, site_class):
        return (
            round(float(lat), COORD_DECIMALS),
            round(float(lon), COORD_DECIMALS),
            site_class,
        )

    present = {key(row.lat, row.lon, row.site_class) for row in table.itertuples()}
    refused = {
        key(entry["lat"], entry["lon"], entry["site_class"]): entry
        for entry in failures
    }
    nodes = list(spec.nodes().itertuples())
    wanted = [
        key(node.lat, node.lon, site_class)
        for site_class in site_classes
        for node in nodes
    ]
    return [refused[k] for k in wanted if k not in present and k in refused]


def report(differences: pd.DataFrame) -> bool:
    """Print the per-metric difference table; True if everything is in tolerance."""
    summary = worst_differences(differences)
    print(f"\n  {'metric':<18}{'max':>12}{'median':>12}")
    worst = 0.0
    for column, stats in summary.items():
        print(f"  {column:<18}{stats['max']:>11.2e}{stats['median']:>12.2e}")
        worst = max(worst, stats["max"])
    ok = worst <= RTOL
    print(f"\n  worst relative difference {worst:.2e} (tolerance {RTOL})")
    print("  PASS" if ok else "  FAIL")
    return ok


def dry_run(spec) -> int:
    """Rebuild the validation sites from committed cache and check them."""
    sites = validation_sites(spec)
    print(f"Dry run from {FROZEN_CACHE} -- no network.")
    print(f"{len(sites)} validation site(s) on exact grid nodes:")
    for _, site in sites.iterrows():
        print(f"  {site['name']:<20} {site['lat']:>7.2f},{site['lon']:>9.2f}")

    built = rows_from_cache(FROZEN_CACHE, sites, SITE_CLASSES, VERSION)
    if built.empty:
        print("\nNo cached entries found for those sites; nothing to compare.")
        return 1

    # Carry the site name so the comparison joins on name and class, never on
    # the reference CSV's set-local id.
    named = built.merge(sites[["name", "lat", "lon"]], on=["lat", "lon"], how="left")
    expected = reference_values(VERSION)[["name", "site_class", *VALUE_COLUMNS]]

    print(f"\nComparing {len(named)} (site, class) rows against {REFERENCE_SET}.")
    return 0 if report(relative_differences(named, expected)) else 1


def database_paths(spec) -> tuple[Path, Path]:
    """``(csv, manifest)`` for one grid."""
    slug = VERSION.lower().replace(" ", "")
    return (
        DATA_DIR / f"{spec.name}_{slug}.csv.gz",
        DATA_DIR / f"{spec.name}_{slug}.json",
    )


def already_built(spec) -> str | None:
    """Why ``spec`` needs no build, or None if it does.

    "Built" is not merely "a file is there". A database records the spec that
    produced it, and a spec that has since moved -- a wider extent, a finer
    step, another site class -- leaves a file that exists and is wrong. Such a
    grid is outstanding, because the alternative is that editing a GridSpec
    silently has no effect until someone deletes a file by hand.
    """
    csv_path, manifest_path = database_paths(spec)
    if not (csv_path.exists() and manifest_path.exists()):
        return None
    try:
        manifest = load_manifest(manifest_path)
    except (OSError, ValueError):
        return None

    grid = manifest.get("grid") or {}
    moved = [
        field
        for field, want in (
            ("lat_min", spec.lat_min),
            ("lat_max", spec.lat_max),
            ("lon_min", spec.lon_min),
            ("lon_max", spec.lon_max),
            ("step", spec.step),
            ("nodes", len(spec)),
        )
        if grid.get(field) != want
    ]
    if moved:
        print(
            f"  the stored database was built from a different spec "
            f"({', '.join(moved)} differ); rebuilding"
        )
        return None

    classes = sorted(manifest.get("site_classes") or {})
    if classes != sorted(SITE_CLASSES):
        print(
            f"  the stored database holds classes {classes}, the code builds "
            f"{sorted(SITE_CLASSES)}; rebuilding"
        )
        return None

    return (
        f"already built: {manifest.get('rows', '?')} rows, "
        f"{len(spec):,} nodes, built {manifest.get('built_at', 'unknown')}"
    )


def run_build(spec, args) -> int:
    """Preflight, then calculate every node, then write the database."""
    result = None
    if args.no_preflight:
        print("Preflight skipped (--no-preflight).")
    else:
        print(f"Preflight: what does sampling at {spec.step} deg cost a map?")
        result = preflight(spec, version_id=VERSION)
        if result.get("checked"):
            across = max(result["midpoint_vs_node"], result["midpoint_vs_neighbour"])
            print(
                f"  hazard across half a cell  {across:.2%}"
                "  (captured by the stored endpoints)"
            )
            print(
                f"  interpolation error        "
                f"{result['interpolation_error']:.2%}"
                f"  (tolerance {result['tolerance']:.0%})"
            )
        print(f"  {result['verdict']}")
        if not result.get("checked"):
            # Distinct from an inadequate grid: the check never got an answer,
            # so nothing has been learned about the spacing either way.
            print("\nStopping: the spacing check could not be evaluated.")
            for line in result.get("attempts", []):
                print(f"    refused {line}")
            print(
                "Re-run to try again -- the service is usually transient about "
                "this --\nor pass --no-preflight to build without the check."
            )
            return 1
        if not result["adequate"]:
            print(
                "\nStopping before the long build: a map drawn from this grid "
                "would misread\nbetween nodes. Reduce --step, or re-run with "
                "--no-preflight to build anyway."
            )
            return 1

    failures: list[dict] = []
    table = build_grid(
        spec,
        SITE_CLASSES,
        VERSION,
        work_dir=WORK_DIR,
        pause=(args.pause, max(args.pause, args.pause_max)),
        limit=args.limit,
        progress=print,
        failures_out=failures,
    )

    refused: list[dict] = []
    expected_rows = len(spec) * len(SITE_CLASSES)
    if args.limit is None and len(table) != expected_rows:
        shortfall = expected_rows - len(table)
        refused = refused_rows(spec, SITE_CLASSES, table, failures)
        if len(refused) != shortfall or len(refused) > MAX_REFUSED:
            print(
                f"\n{len(table):,} of {expected_rows:,} rows present. "
                f"{len(refused):,} of the {shortfall:,} missing pair(s) were "
                "refused by the service in this run; the rest were not reached.\n"
                "Re-run to retry them. Not writing a partial database."
            )
            return 1
        print(
            f"\n{len(refused)} (node, class) pair(s) the service would not "
            f"compute, within the allowance of {MAX_REFUSED}:"
        )
        for entry in refused:
            print(
                f"    {entry['lat']:.4f},{entry['lon']:.4f} "
                f"[{entry['site_class']}]  {entry['error']}"
            )
        print("  Declared in the manifest; validation will expect exactly these.")

    if args.limit is not None:
        # A sample is for proving the live path works, not for publishing. It
        # must not land on the canonical path, where it would overwrite a real
        # database with a handful of rows that validation would then reject.
        print(
            f"\n{len(table):,} row(s) calculated and kept in the ledger at "
            f"{WORK_DIR.relative_to(REPO_ROOT)}.\nNo database written: --limit "
            "builds a sample. Re-run without it to build the whole grid; the "
            "sample's rows are already done and will be skipped."
        )
        return 0

    slug = VERSION.lower().replace(" ", "")
    csv_path = write_grid(table, DATA_DIR / f"{spec.name}_{slug}.csv.gz")
    manifest = build_manifest(
        spec,
        SITE_CLASSES,
        VERSION,
        table,
        result,
        repo_root=REPO_ROOT,
        refused=refused,
    )
    manifest_path = write_manifest(manifest, DATA_DIR / f"{spec.name}_{slug}.json")

    print(f"\nWrote {csv_path} ({csv_path.stat().st_size / 1024:.0f} kB)")
    print(f"Wrote {manifest_path}")
    print("\nNow run: python scripts/validate_grid.py")
    return 0


def with_step(spec, args):
    """``spec``, or a copy at the overridden --step."""
    if args.step is None:
        return spec
    return type(spec)(
        lat_min=spec.lat_min,
        lat_max=spec.lat_max,
        lon_min=spec.lon_min,
        lon_max=spec.lon_max,
        step=args.step,
        name=spec.name,
        # Carried over deliberately: without it a --step build would record no
        # coastline and a map could not be clipped to the shore.
        coastline=spec.coastline,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dry-run-from-cache",
        action="store_true",
        help="check the builder against committed values, with no network",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="no-op; resuming from the ledger is automatic. Kept so that saying "
        "so explicitly is possible, and only silences the reminder",
    )
    ap.add_argument(
        "--grid",
        choices=sorted(GRIDS),
        nargs="+",
        default=None,
        help="which grid(s) to build (default: every grid not already built)",
    )
    ap.add_argument(
        "--rebuild",
        action="store_true",
        help="build even a grid whose database is already current. The ledger "
        "still applies, so this is cheap where a previous run's working "
        "directory survives and a full re-pull where it does not",
    )
    ap.add_argument("--limit", type=int, help="stop after this many nodes (sampling)")
    ap.add_argument(
        "--no-preflight", action="store_true", help="skip the grid-spacing check"
    )
    ap.add_argument("--step", type=float, help="override the grid step, in degrees")
    ap.add_argument(
        "--pause",
        type=float,
        default=PAUSE_RANGE[0],
        help=f"minimum seconds between calls (default {PAUSE_RANGE[0]:.0f})",
    )
    ap.add_argument(
        "--pause-max",
        type=float,
        default=PAUSE_RANGE[1],
        help=f"maximum seconds between calls (default {PAUSE_RANGE[1]:.0f}); "
        "each wait is drawn uniformly in between. Set both to 0 for no spacing",
    )
    args = ap.parse_args(argv)

    specs = [with_step(GRIDS[name], args) for name in (args.grid or sorted(GRIDS))]
    for spec in specs:
        spec.validate()

    if args.dry_run_from_cache:
        return max(dry_run(spec) for spec in specs)

    outcomes = {}
    for spec in specs:
        print(f"\n{'=' * 70}\n{spec.name}\n{'=' * 70}")
        built = None if args.rebuild else already_built(spec)
        if built:
            print(f"  SKIP  {built}")
            print("        pass --rebuild to build it anyway.")
            outcomes[spec.name] = "skip"
            continue
        print(
            f"{len(spec):,} nodes x {len(SITE_CLASSES)} classes = "
            f"{len(spec) * len(SITE_CLASSES):,} calls for {VERSION}"
        )
        if not args.resume:
            print("(--resume continues an interrupted run from the ledger)")
        # Each grid stands alone: one that the service refuses should not take
        # the others down with it, since the point of the sweep is to leave a
        # machine with as much built as could be.
        outcomes[spec.name] = "fail" if run_build(spec, args) else "pass"

    if len(outcomes) > 1:
        print(f"\n{'=' * 70}")
        for name, outcome in outcomes.items():
            print(f"  {outcome.upper():5s} {name}")
    failed = [name for name, outcome in outcomes.items() if outcome == "fail"]
    if failed:
        print(f"\nIncomplete: {', '.join(failed)}. Re-run to continue.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


# sort_grid is re-exported for the validator, which checks the stored file is
# in the one order write_grid ever produces.
__all__ = ["main", "sort_grid", "validation_sites", "reference_values", "RTOL"]
