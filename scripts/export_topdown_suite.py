#!/usr/bin/env python3
"""Export copy-ready top-down trajectory views for a tracking suite."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


TARGET_COLOR = "#e45756"
PURSUER_COLOR = "#2f80ed"
RADAR_COLOR = "#7f8c8d"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_frames(path: Path) -> dict[str, list[Any]]:
    data = {
        "time": [], "target_x": [], "target_y": [], "target_z": [],
        "pursuer_x": [], "pursuer_y": [], "pursuer_z": [], "guidance": [],
    }
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            target = record["target_position_m"]
            pursuer = record["pursuer_position_m"]
            data["time"].append(float(record["sim_time_s"]))
            data["target_x"].append(float(target[0]))
            data["target_y"].append(float(target[1]))
            data["target_z"].append(float(target[2]))
            data["pursuer_x"].append(float(pursuer[0]))
            data["pursuer_y"].append(float(pursuer[1]))
            data["pursuer_z"].append(float(pursuer[2]))
            data["guidance"].append(str(record["guidance_source"]))
    if not data["time"]:
        raise ValueError(f"no frames in {path}")
    return data


def nearest_index(times: list[float], event: dict[str, Any] | None) -> int | None:
    if not event or event.get("time_s") is None:
        return None
    value = float(event["time_s"])
    return min(range(len(times)), key=lambda index: abs(times[index] - value))


def draw_case(ax, case: dict[str, Any], show_labels: bool = True) -> None:
    trajectory = case["trajectory"]
    result = case["result"]
    radius = float(result["scenario"]["radar_radius_m"])
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, linestyle="--",
                            linewidth=1.1, color=RADAR_COLOR, alpha=0.75))
    ax.plot(trajectory["target_x"], trajectory["target_y"], color=TARGET_COLOR,
            linewidth=2.0, label="Zieldrohne")
    ax.plot(trajectory["pursuer_x"], trajectory["pursuer_y"], color=PURSUER_COLOR,
            linewidth=2.0, label="Verfolger")
    ax.scatter([trajectory["target_x"][0]], [trajectory["target_y"][0]],
               color=TARGET_COLOR, marker="o", s=38, zorder=5)
    ax.scatter([trajectory["pursuer_x"][0]], [trajectory["pursuer_y"][0]],
               color=PURSUER_COLOR, marker="o", s=38, zorder=5)
    ax.scatter([trajectory["target_x"][-1]], [trajectory["target_y"][-1]],
               color=TARGET_COLOR, marker="x", s=50, zorder=5)
    ax.scatter([trajectory["pursuer_x"][-1]], [trajectory["pursuer_y"][-1]],
               color=PURSUER_COLOR, marker="x", s=50, zorder=5)
    events = result.get("events", {})
    for name, marker, color in (
        ("launch", "*", "#f2c94c"),
        ("camera_handoff", "D", "#9b51e0"),
        ("physical_contact", "X", "#27ae60"),
        ("miss_abort", "X", "#111111"),
    ):
        index = nearest_index(trajectory["time"], events.get(name))
        if index is not None:
            ax.scatter([trajectory["pursuer_x"][index]],
                       [trajectory["pursuer_y"][index]], marker=marker,
                       color=color, edgecolors="white", linewidths=0.6,
                       s=75, zorder=8)
    minimum_index = min(
        range(len(trajectory["time"])),
        key=lambda index: math.hypot(
            trajectory["target_x"][index] - trajectory["pursuer_x"][index],
            trajectory["target_y"][index] - trajectory["pursuer_y"][index],
        ),
    )
    ax.scatter([trajectory["pursuer_x"][minimum_index]],
               [trajectory["pursuer_y"][minimum_index]], marker="o",
               facecolors="none", edgecolors="#f2994a", linewidths=2,
               s=90, zorder=7)
    limit = max(
        radius * 1.08,
        max(abs(value) for key in ("target_x", "target_y", "pursuer_x", "pursuer_y")
            for value in trajectory[key]) * 1.05,
    )
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#dfe6e9", linewidth=0.6)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    outcome = "KONTAKT" if result.get("physical_contact_reached") else "VERFEHLT"
    ax.set_title(
        f"{case['index']:02d} – {case['id']}\n{outcome}, min. Abstand "
        f"{float(result['minimum_separation_m']):.2f} m",
        fontsize=10,
    )
    if show_labels:
        ax.legend(loc="upper right", fontsize=8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    suite_dir = args.suite_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    summary = load_json(suite_dir / "summary.json")
    cases = []
    for record in summary["cases"]:
        case_dir = suite_dir / record["directory"]
        cases.append({
            "index": int(record["index"]),
            "id": str(record["id"]),
            "record": record,
            "result": load_json(case_dir / "result.json"),
            "trajectory": load_frames(case_dir / "frames.jsonl"),
            "case_dir": case_dir,
        })

    legend_handles = [
        Line2D([0], [0], color=TARGET_COLOR, lw=2, label="Zieldrohne"),
        Line2D([0], [0], color=PURSUER_COLOR, lw=2, label="Verfolger"),
        Line2D([0], [0], color=RADAR_COLOR, lw=1, ls="--", label="Radargrenze"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f2c94c",
               markersize=11, label="Startsignal"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#9b51e0",
               markersize=8, label="Kameraübernahme"),
        Line2D([0], [0], marker="o", color="#f2994a", markerfacecolor="none",
               markersize=9, label="Engste Annäherung"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#27ae60",
               markersize=9, label="Physischer Kontakt"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#111111",
               markersize=9, label="Miss-Abbruch"),
    ]

    for case in cases:
        figure, ax = plt.subplots(figsize=(9, 9), constrained_layout=True)
        draw_case(ax, case, show_labels=False)
        ax.legend(handles=legend_handles, loc="upper right", fontsize=8)
        stem = f"case_{case['index']:02d}_{case['id']}"
        figure.savefig(output_dir / f"{stem}_trajectory.png", dpi=180)
        plt.close(figure)
        shutil.copy2(case["case_dir"] / "radar_topdown.mp4",
                     output_dir / f"{stem}_topdown.mp4")

    figure, axes = plt.subplots(2, 4, figsize=(22, 11), constrained_layout=True)
    for ax, case in zip(axes.flat, cases):
        draw_case(ax, case, show_labels=False)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles=legend_handles, loc="center", fontsize=12,
                         frameon=False)
    figure.suptitle("Tracking-Suite 152922 – vollständige Top-down-Flugbahnen",
                    fontsize=17)
    figure.savefig(output_dir / "00_all_cases_grid.png", dpi=180)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(11, 11), constrained_layout=True)
    radius = float(cases[0]["result"]["scenario"]["radar_radius_m"])
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, linestyle="--",
                            linewidth=1.2, color=RADAR_COLOR))
    palette = plt.get_cmap("tab10")
    all_values = []
    for offset, case in enumerate(cases):
        trajectory = case["trajectory"]
        color = palette(offset)
        ax.plot(trajectory["target_x"], trajectory["target_y"], color=color,
                linewidth=2.0, label=f"{case['index']:02d} Ziel: {case['id']}")
        ax.plot(trajectory["pursuer_x"], trajectory["pursuer_y"], color=color,
                linewidth=1.5, linestyle="--", alpha=0.9)
        all_values.extend(trajectory["target_x"] + trajectory["target_y"]
                          + trajectory["pursuer_x"] + trajectory["pursuer_y"])
    limit = max(radius * 1.08, max(abs(value) for value in all_values) * 1.05)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="x [m]", ylabel="y [m]",
           title="Alle Flugbahnen überlagert (durchgezogen: Ziel, gestrichelt: Verfolger)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#dfe6e9", linewidth=0.6)
    ax.legend(loc="upper left", fontsize=8)
    figure.savefig(output_dir / "00_all_trajectories_overlay.png", dpi=180)
    plt.close(figure)

    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "result", "minimum_distance_m", "frames",
                         "yolo_detections", "camera_handoffs"])
        for case in cases:
            record = case["record"]
            writer.writerow([
                case["id"],
                "physical_contact" if record["physical_contact_reached"] else "missed",
                record["minimum_range_m"], record["frames_processed"],
                record["frames_with_yolo_detection"], record["camera_handoff_count"],
            ])
    (output_dir / "README.txt").write_text(
        "Top-down export of SLURM run 152922\n\n"
        "Files:\n"
        "- 00_all_cases_grid.png: all seven complete trajectories\n"
        "- 00_all_trajectories_overlay.png: all cases in one coordinate system\n"
        "- case_*_trajectory.png: complete static path for one case\n"
        "- case_*_topdown.mp4: chronological top-down radar video\n"
        "- results.csv: compact outcome table\n\n"
        "Colors/markers: red=target, blue=pursuer, dashed circle=7 km radar, "
        "yellow star=launch, purple diamond=camera handoff, orange ring=closest "
        "approach, green X=physical contact, black X=miss abort.\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output_dir), "cases": len(cases),
                      "files": len(list(output_dir.iterdir()))}, indent=2))


if __name__ == "__main__":
    main()
