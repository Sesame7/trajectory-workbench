"""Run one planner on a repeatable set of closed surveys. See benchmarks/README.md."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def _obstacle_site(folder: Path, count: int) -> Polygon:
    def ring(text: str) -> list[tuple[float, float]]:
        return [(float(x), float(y)) for x, y in (line.split() for line in text.splitlines())]

    outer = (folder / "outer_polygon").read_text().strip()
    holes = (folder / "holes").read_text().strip().split("\n\n")
    if len(holes) != count:
        raise ValueError(f"Expected {count} holes in {folder}")
    return Polygon(ring(outer), [ring(hole) for hole in holes])


def _examples():
    from data.generators import generate_area

    for name in ("Rectangle", "Area with obstacle", "Concave area", "Irregular site"):
        yield name, generate_area(name)
    # Define these here so the tagged planner sees the same examples.
    yield "L-shaped site", Polygon([(0, 0), (140, 0), (140, 40), (40, 40), (40, 140), (0, 140)])
    yield "Two wings", box(0, 0, 220, 40).union(box(0, 40, 30, 140)).union(box(190, 40, 220, 140))
    yield "Short wings", box(0, 0, 150, 25).union(box(0, 25, 25, 65)).union(box(125, 25, 150, 65))
    yield "Oblique", box(0, 0, 180, 40).union(Polygon([(10, 40), (50, 40), (110, 160), (70, 160)]))
    yield (
        "Comb",
        unary_union([box(0, 0, 240, 40), *(box(x, 40, x + 20, 160) for x in (0, 70, 140, 220))]),
    )


def _sites(ac300: Path | None, holdout: Path | None = None):
    if holdout is None:
        yield from _examples()
    root = holdout or ac300
    if root is None:
        return
    for count in range(1, 16):
        for instance in (7, 17) if holdout else (0,):
            name = f"AC{count}_{instance:04d}"
            yield name, _obstacle_site(root / name, count)


def _measure(site, area, footprint, mode, target):
    from algorithms.coverage import optimize_sweep_angle, plan_lawn_mower_coverage
    from algorithms.coverage_turns import check_turn_radius

    options: dict = dict(spacing=10.0, speed=5.0, reduce_transit=True, return_to_start=True)
    if footprint != "strip":
        options.update(working_radius=5.0, edge_passes=footprint == "edges")
    if mode == "local":
        options["local_sweeps"] = True
    started = perf_counter()
    if mode == "fixed":
        plan = plan_lawn_mower_coverage(area, **options)
    else:
        plan = optimize_sweep_angle(area, minimum_coverage=target, **options)
    elapsed = perf_counter() - started
    turns = check_turn_radius(plan, 3)
    m = plan.metrics
    meta = plan.metadata
    path = plan.geometry["path"]
    assert path.coords[0] == path.coords[-1] and area.buffer(1e-7).covers(path)
    if footprint != "strip":
        assert path.distance(area.boundary) >= 5 - 1e-7
    local = meta.get("local_search", {})
    regions = meta.get("regions", [])
    return {
        "site": site,
        "footprint": footprint,
        "mode": mode,
        "target_pct": target if mode != "fixed" else "",
        "target_met": meta.get("angle_search", {}).get("met_target", ""),
        "base_deg": meta["angle_degrees"],
        "local_deg": " ".join(f"{region['angle_degrees']:.6g}" for region in regions),
        "start_x": path.coords[0][0],
        "start_y": path.coords[0][1],
        "regions": len(regions),
        "alternatives": max(0, len(local.get("candidates", [])) - 1),
        "skipped_layouts": len(local.get("skipped", [])),
        "passes": m["Survey passes"],
        "coverage_pct": m["Swath coverage (%)"],
        "repeat_pct": m["Repeated coverage (%)"],
        "length_m": m["Path length (m)"],
        "transit_m": m["Transit length (m)"],
        "rate_m2_s": m["Covered area rate (m²/s)"],
        "turn_conflicts_3m": sum(issue != "" for issue in turns["Issue"]),
        "planner_ms": round(elapsed * 1000, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixed", "single", "local"])
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--target", type=float, default=98)
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--ac300", type=Path, help="Add 15 development cases from AC300")
    sample.add_argument("--holdout", type=Path, help="Run only the 30 held-out cases from AC300")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.source / "algorithms" / "coverage.py").is_file():
        parser.error("--source must point to a Trajectory Workbench checkout")
    sys.path.insert(0, str(args.source.resolve()))

    rows = []
    for name, area in _sites(args.ac300, args.holdout):
        tools = ["strip"]
        if name in ("L-shaped site", "Irregular site"):
            tools.extend(["disc", "edges"])
        for footprint in tools:
            rows.append(_measure(name, area, footprint, args.mode, args.target))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} routes to {args.output}")


if __name__ == "__main__":
    main()
