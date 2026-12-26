#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

ROOT_DIR = Path(__file__).resolve().parents[1]
SOLVER_BIN = ROOT_DIR / "solver"
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
TAB_DIR = ROOT_DIR / "tables"
REPORT_DIR = ROOT_DIR / "report"
ALPHA_VALUES = [0.0, 0.1, 1.0, 10.0]
EXTENDED_ALPHA_VALUES = [
    11.0, 12.0, 13.0, 13.1,
    -1.0, -10.0, -11.0, -12.0, -13.0, -13.1,
    13.2, 13.5, 14.0, 20.0,
]
BASE_STEPS = 2048
STABILITY_PERCENTAGES = [
    -500, -300, -100, -50, -25, -10, -5, 0,
    5, 10, 25, 50, 100, 300, 500,
]
STABILITY_RADII_PERCENTAGES = [5, 10, 25, 50, 100, 300, 500]
SAME_SOLUTION_TOLERANCE = 1e-6
RESIDUAL_TOLERANCES = [1e-4, 1e-6, 1e-8, 1e-10]

plt.rcParams["font.size"] = 11
plt.rcParams["lines.linewidth"] = 2.0
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["figure.autolayout"] = True


def ensure_directories():
    for directory in [DATA_DIR, FIG_DIR, TAB_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def build_project():
    print("[--->] Компиляция C++ проекта...")
    subprocess.run(["make"], cwd=ROOT_DIR, check=True)
    print("[OK] Проект успешно собран.")


def run_solver(
    alpha,
    steps,
    csv_file,
    initial_guess=None,
    residual_tolerance=None,
    allow_failure=False,
):
    command = [
        str(SOLVER_BIN),
        "--alpha",
        str(alpha),
        "--steps",
        str(steps),
    ]
    if initial_guess is not None:
        command.extend(
            [
                "--guess-acceleration",
                str(initial_guess[0]),
                "--guess-jerk",
                str(initial_guess[1]),
            ]
        )
    if residual_tolerance is not None:
        command.extend(["--residual-tolerance", str(residual_tolerance)])
    command.extend(["--out", str(csv_file)])

    result = subprocess.run(
        command,
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if allow_failure:
            return {
                "returncode": str(result.returncode),
                "error": result.stderr.strip(),
            }, None
        raise RuntimeError(
            f"Солвер завершился с кодом {result.returncode} "
            f"(alpha={alpha:g}, steps={steps}):\n{result.stderr}"
        )

    metadata = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            metadata[key] = value
    metadata["returncode"] = str(result.returncode)
    with csv_file.open(newline="", encoding="utf-8") as file:
        trajectory = [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]
    return metadata, trajectory


def nominal_initial_guess():
    final_time = math.pi / 2.0
    jerk = 3.0 * (
        5.0 * final_time**4 / 48.0 + 2.0 * final_time - 1.0
    ) / final_time**3
    acceleration = final_time**2 / 4.0 - jerk * final_time
    return acceleration, jerk


def run_initial_guess_stability_experiment(reference_solutions):
    nominal_acceleration, nominal_jerk = nominal_initial_guess()
    rows = []

    with tempfile.TemporaryDirectory(prefix="shooting-stability-") as temp_dir:
        temp_dir = Path(temp_dir)
        for alpha in ALPHA_VALUES:
            total_trials = len(STABILITY_PERCENTAGES) ** 2
            completed_trials = 0
            print(
                f"[INFO] Устойчивость начального приближения: "
                f"alpha={alpha:g}, 0/{total_trials}",
                flush=True,
            )
            reference_metadata, reference_trajectory = reference_solutions[alpha]
            reference_acceleration = float(reference_metadata["initial_acceleration"])
            reference_jerk = float(reference_metadata["initial_jerk"])
            reference_position = [point["x"] for point in reference_trajectory]

            for delta_acceleration_percent in STABILITY_PERCENTAGES:
                for delta_jerk_percent in STABILITY_PERCENTAGES:
                    initial_guess = (
                        nominal_acceleration
                        * (1.0 + delta_acceleration_percent / 100.0),
                        nominal_jerk * (1.0 + delta_jerk_percent / 100.0),
                    )

                    if delta_acceleration_percent == 0 and delta_jerk_percent == 0:
                        metadata, trajectory = reference_metadata, reference_trajectory
                    else:
                        csv_file = temp_dir / (
                            f"alpha{alpha:g}_a{delta_acceleration_percent:+d}"
                            f"_j{delta_jerk_percent:+d}.csv"
                        )
                        metadata, trajectory = run_solver(
                            alpha,
                            BASE_STEPS,
                            csv_file,
                            initial_guess=initial_guess,
                            allow_failure=True,
                        )

                    returncode = int(metadata["returncode"])
                    if trajectory is None:
                        residual_inf = math.nan
                        parameter_difference = math.nan
                        position_difference = math.nan
                        converged = False
                        same_solution = False
                    else:
                        residual_inf = max(
                            abs(float(metadata["terminal_x_residual"])),
                            abs(float(metadata["terminal_acceleration_residual"])),
                        )
                        converged = (
                            returncode == 0
                            and math.isfinite(residual_inf)
                            and residual_inf <= 1e-8
                        )
                        parameter_difference = max(
                            abs(
                                float(metadata["initial_acceleration"])
                                - reference_acceleration
                            )
                            / (1.0 + abs(reference_acceleration)),
                            abs(float(metadata["initial_jerk"]) - reference_jerk)
                            / (1.0 + abs(reference_jerk)),
                        )
                        position_difference = max(
                            abs(point["x"] - reference_x)
                            for point, reference_x in zip(
                                trajectory, reference_position
                            )
                        )
                        same_solution = (
                            converged
                            and parameter_difference <= SAME_SOLUTION_TOLERANCE
                            and position_difference <= SAME_SOLUTION_TOLERANCE
                        )

                    rows.append(
                        {
                            "alpha": alpha,
                            "delta_acceleration_percent": delta_acceleration_percent,
                            "delta_jerk_percent": delta_jerk_percent,
                            "requested_acceleration": initial_guess[0],
                            "requested_jerk": initial_guess[1],
                            "returncode": returncode,
                            "converged": int(converged),
                            "same_solution": int(same_solution),
                            "residual_inf": residual_inf,
                            "relative_parameter_difference": parameter_difference,
                            "max_position_difference": position_difference,
                            "error": metadata.get("error", ""),
                        }
                    )
                    completed_trials += 1
                    if completed_trials % 25 == 0 or completed_trials == total_trials:
                        print(
                            f"[INFO] Устойчивость начального приближения: "
                            f"alpha={alpha:g}, "
                            f"{completed_trials}/{total_trials}",
                            flush=True,
                        )

    with tempfile.TemporaryDirectory(prefix="shooting-stress-") as temp_dir:
        stress_metadata, _ = run_solver(
            10.0,
            BASE_STEPS,
            Path(temp_dir) / "extreme_start.csv",
            initial_guess=(1e150, 1e150),
            allow_failure=True,
        )
    if int(stress_metadata["returncode"]) == 0:
        stress_note = (
            r"\noindent\textit{Дополнительный стресс-тест:} при "
            r"$\alpha=10$ и старте $(s_1,s_2)=(10^{150},10^{150})$ "
            r"солвер сошелся. Этот отдельный тест также не доказывает "
            r"сходимость с любого начального приближения."
        )
    else:
        stress_note = (
            r"\noindent\textit{Дополнительный стресс-тест:} при "
            r"$\alpha=10$ и старте $(s_1,s_2)=(10^{150},10^{150})$ "
            r"солвер не сошелся. Поэтому сходимость с произвольного "
            r"начального приближения утверждать нельзя."
        )
    (TAB_DIR / "initial_guess_stability_note.tex").write_text(
        stress_note + "\n", encoding="utf-8"
    )

    write_csv(
        TAB_DIR / "initial_guess_stability.csv",
        [
            "alpha",
            "delta_acceleration_percent",
            "delta_jerk_percent",
            "requested_acceleration",
            "requested_jerk",
            "returncode",
            "converged",
            "same_solution",
            "residual_inf",
            "relative_parameter_difference",
            "max_position_difference",
            "error",
        ],
        rows,
    )

    summary = []
    for alpha in ALPHA_VALUES:
        alpha_rows = [row for row in rows if row["alpha"] == alpha]
        stable_radius_percent = 0
        for radius_percent in STABILITY_RADII_PERCENTAGES:
            centered_square = [
                row
                for row in alpha_rows
                if abs(row["delta_acceleration_percent"]) <= radius_percent
                and abs(row["delta_jerk_percent"]) <= radius_percent
            ]
            expected_axis_points = sum(
                abs(value) <= radius_percent for value in STABILITY_PERCENTAGES
            )
            expected_points = expected_axis_points**2
            if (
                len(centered_square) == expected_points
                and all(row["same_solution"] for row in centered_square)
            ):
                stable_radius_percent = radius_percent
            else:
                break

        same_solution_count = sum(row["same_solution"] for row in alpha_rows)
        summary.append(
            {
                "alpha": alpha,
                "same_solution_count": same_solution_count,
                "total_count": len(alpha_rows),
                "stable_radius_percent": stable_radius_percent,
            }
        )

    table_lines = [
        r"\begin{tabular}{rrr}",
        r"\toprule",
        r"$\alpha$ & Совпадение с базовой экстремаль (из 225) & "
        r"Проверенный радиус квадрата, \% \\",
        r"\midrule",
    ]
    for row in summary:
        table_lines.append(
            f'{row["alpha"]:g} & '
            f'{row["same_solution_count"]}/{row["total_count"]} & '
            f'{row["stable_radius_percent"]}\\% \\\\'
        )
    table_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "initial_guess_stability.tex").write_text(
        "\n".join(table_lines) + "\n", encoding="utf-8"
    )

    colormap = ListedColormap(["#d95f5f", "#2ca25f", "#f0ad4e"])
    normalization = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], colormap.N)
    figure, axes = plt.subplots(2, 2, figsize=(10.0, 7.5), sharex=True, sharey=True)
    figure.set_layout_engine("none")
    tick_indices = [0, 4, 7, 10, 14]
    for axis, alpha in zip(axes.flat, ALPHA_VALUES):
        alpha_rows = [row for row in rows if row["alpha"] == alpha]
        lookup = {
            (
                row["delta_acceleration_percent"],
                row["delta_jerk_percent"],
            ): row
            for row in alpha_rows
        }
        grid = []
        for delta_jerk_percent in STABILITY_PERCENTAGES:
            grid_row = []
            for delta_acceleration_percent in STABILITY_PERCENTAGES:
                row = lookup[(delta_acceleration_percent, delta_jerk_percent)]
                if not row["converged"]:
                    status = 0
                elif row["same_solution"]:
                    status = 1
                else:
                    status = 2
                grid_row.append(status)
            grid.append(grid_row)

        axis.imshow(
            grid,
            origin="lower",
            interpolation="nearest",
            cmap=colormap,
            norm=normalization,
            aspect="equal",
        )
        axis.set_title(fr"$\alpha={alpha:g}$")
        axis.set_xticks(
            tick_indices,
            labels=[str(STABILITY_PERCENTAGES[index]) for index in tick_indices],
        )
        axis.set_yticks(
            tick_indices,
            labels=[str(STABILITY_PERCENTAGES[index]) for index in tick_indices],
        )
        axis.set_xticks(
            [index - 0.5 for index in range(len(STABILITY_PERCENTAGES) + 1)],
            minor=True,
        )
        axis.set_yticks(
            [index - 0.5 for index in range(len(STABILITY_PERCENTAGES) + 1)],
            minor=True,
        )
        axis.grid(which="minor", color="white", linewidth=0.4)
        axis.tick_params(which="minor", bottom=False, left=False)

    figure.subplots_adjust(
        left=0.13, right=0.98, bottom=0.22, top=0.95, wspace=0.12, hspace=0.22
    )
    figure.supxlabel(
        r"Изменение начального ускорения $\delta_1$, %", y=0.12
    )
    figure.supylabel(r"Изменение начального рывка $\delta_2$, %", x=0.045)
    legend_handles = [
        Patch(facecolor="#d95f5f", label="Нет сходимости"),
        Patch(facecolor="#2ca25f", label="Та же экстремаль"),
        Patch(facecolor="#f0ad4e", label="Другое решение"),
    ]
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.025),
        ncol=3,
        frameon=False,
    )
    figure.savefig(FIG_DIR / "initial_guess_stability.png", dpi=180)
    plt.close(figure)
    print("[OK] Проверена устойчивость пристрелки к начальным параметрам.")


def write_csv(filename, fieldnames, rows):
    with filename.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_results_table(results):
    write_csv(
        TAB_DIR / "results.csv",
        [
            "alpha",
            "initial_acceleration",
            "initial_jerk",
            "objective",
            "terminal_x_residual",
            "terminal_acceleration_residual",
            "solve_time_ms",
            "newton_iterations",
        ],
        results,
    )

    lines = [
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"$\alpha$ & $\ddot{x}(0)$ & $\dddot{x}(0)$ & $J_\alpha[x]$ & "
        r"$\|F\|_\infty$ & Время, мс \\",
        r"\midrule",
    ]
    for row in results:
        residual = max(
            abs(float(row["terminal_x_residual"])),
            abs(float(row["terminal_acceleration_residual"])),
        )
        lines.append(
            f'{float(row["alpha"]):g} & '
            f'{float(row["initial_acceleration"]):.8f} & '
            f'{float(row["initial_jerk"]):.8f} & '
            f'{float(row["objective"]):.10f} & '
            f'{residual:.2e} & '
            f'{float(row["solve_time_ms"]):.3f} \\\\'
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_convergence_table(rows):
    lines = [
        r"\subsection{Оценка сходимости}",
        r"\begin{table}[H]",
        r"    \centering",
        r"    \caption{Сходимость траектории для $\alpha=10$}",
        r"    \begin{tabular}{rrrr}",
        r"    \toprule",
        r"    Число шагов & $h$ & $\max|x_h-x_{\rm ref}|$ & Порядок \\",
        r"    \midrule",
    ]
    for index, row in enumerate(rows[:-1]):
        order = f'{row["estimated_order"]:.2f}' if index > 0 else "--"
        lines.append(
            f'    {row["steps"]} & {row["step_size"]:.3e} & '
            f'{row["max_position_difference"]:.3e} & '
            f'{order} \\\\'
        )
    lines.extend(
        [
            r"    \bottomrule",
            r"    \end{tabular}",
            r"\end{table}",
        ]
    )
    (TAB_DIR / "convergence_section.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_extended_alpha_experiment(reference_solutions):
    positive_solutions = {
        alpha: solution for alpha, solution in reference_solutions.items()
    }
    extended_trajectories = {
        alpha: trajectory
        for alpha, (_, trajectory) in reference_solutions.items()
    }
    rows = []

    for alpha in EXTENDED_ALPHA_VALUES:
        csv_file = DATA_DIR / f"extended_trajectory_alpha{alpha:g}.csv"
        metadata, trajectory = run_solver(
            alpha,
            BASE_STEPS,
            csv_file,
            allow_failure=True,
        )
        if trajectory is None:
            rows.append(
                {
                    "alpha": alpha,
                    "status": "не сошлось",
                    "initial_acceleration": math.nan,
                    "initial_jerk": math.nan,
                    "objective": math.nan,
                    "residual_inf": math.nan,
                    "mirror_position_difference": math.nan,
                    "error": metadata.get("error", ""),
                }
            )
            print(
                f"[WARN] alpha={alpha:g}: метод продолжения/Ньютона не сошелся"
            )
            continue

        extended_trajectories[alpha] = trajectory
        residual_inf = max(
            abs(float(metadata["terminal_x_residual"])),
            abs(float(metadata["terminal_acceleration_residual"])),
        )
        mirror_difference = math.nan
        mirror_control_difference = math.nan
        if alpha < 0:
            positive_reference = positive_solutions.get(abs(alpha))
            if positive_reference is None:
                raise RuntimeError(
                    f"Отсутствует решение для проверки симметрии "
                    f"alpha={abs(alpha):g}."
                )
            positive_trajectory = positive_reference[1]
            mirror_difference = max(
                abs(point["x"] - positive_point["x"])
                for point, positive_point in zip(trajectory, positive_trajectory)
            )
            mirror_control_difference = max(
                abs(point["ddx"] - positive_point["ddx"])
                for point, positive_point in zip(trajectory, positive_trajectory)
            )
            if max(mirror_difference, mirror_control_difference) > 1e-10:
                raise RuntimeError(
                    f"Нарушена симметрия alpha=±{abs(alpha):g}: "
                    f"max |Δx|={mirror_difference:.3e}, "
                    f"max |Δu|={mirror_control_difference:.3e}."
                )
        else:
            positive_solutions[alpha] = (metadata, trajectory)

        rows.append(
            {
                "alpha": alpha,
                "status": "сошлось",
                "initial_acceleration": float(metadata["initial_acceleration"]),
                "initial_jerk": float(metadata["initial_jerk"]),
                "objective": float(metadata["objective"]),
                "residual_inf": residual_inf,
                "mirror_position_difference": mirror_difference,
                "error": "",
            }
        )
        print(
            f"[OK] extended alpha={alpha:g}: "
            f"||F||inf={residual_inf:.2e}"
        )

    write_csv(
        TAB_DIR / "extended_alpha.csv",
        [
            "alpha",
            "status",
            "initial_acceleration",
            "initial_jerk",
            "objective",
            "residual_inf",
            "mirror_position_difference",
            "error",
        ],
        rows,
    )

    table_lines = [
        r"\small",
        r"\begin{tabular}{crrrrrr}",
        r"\toprule",
        r"$\alpha$ & Статус & $\ddot{x}(0)$ & $x^{(3)}(0)$ & "
        r"$J_\alpha$ & $\|F\|_\infty$ & $\Delta x$ к $+|\alpha|$ \\",
        r"\midrule",
    ]
    for row in rows:
        if row["status"] != "сошлось":
            table_lines.append(
                f'{row["alpha"]:g} & Нет сходимости & -- & -- & -- & -- & -- \\\\'
            )
            continue
        mirror_difference = (
            f'{row["mirror_position_difference"]:.2e}'
            if math.isfinite(row["mirror_position_difference"])
            else "--"
        )
        table_lines.append(
            f'{row["alpha"]:g} & Сошлось & '
            f'{row["initial_acceleration"]:.5f} & '
            f'{row["initial_jerk"]:.5f} & '
            f'{row["objective"]:.7f} & '
            f'{row["residual_inf"]:.2e} & '
            f'{mirror_difference} \\\\'
        )
    table_lines.extend([r"\bottomrule", r"\end{tabular}", r"\normalsize"])
    (TAB_DIR / "extended_alpha.tex").write_text(
        "\n".join(table_lines) + "\n", encoding="utf-8"
    )

    main_trajectories = {
        alpha: trajectory
        for alpha, (_, trajectory) in reference_solutions.items()
    }
    plot_trajectories(
        main_trajectories,
        FIG_DIR / "trajectories.png",
        "Основной набор параметров",
    )
    extended_plot_alphas = []
    for alpha in EXTENDED_ALPHA_VALUES:
        if alpha > 0.0:
            extended_plot_alphas.append(alpha)
        elif alpha < 0.0:
            extended_plot_alphas.extend((abs(alpha), alpha))
    extended_only_trajectories = {}
    for alpha in extended_plot_alphas:
        if alpha < 0.0:
            extended_only_trajectories[alpha] = extended_trajectories[alpha]
        elif alpha in positive_solutions:
            extended_only_trajectories[alpha] = positive_solutions[alpha][1]
    plot_trajectories(
        extended_only_trajectories,
        FIG_DIR / "extended_trajectories.png",
        "Расширенный набор параметров",
    )
    return rows


def plot_trajectories(trajectories, output_path, plot_title):
    figure, axes = plt.subplots(2, 1, figsize=(8.0, 7.8), sharex=True)
    magnitudes = sorted({abs(alpha) for alpha in trajectories})
    colors = {
        magnitude: plt.get_cmap("tab10")(index % 10)
        for index, magnitude in enumerate(magnitudes)
    }
    for alpha, trajectory in trajectories.items():
        time = [row["t"] for row in trajectory]
        position = [row["x"] for row in trajectory]
        acceleration = [row["ddx"] for row in trajectory]
        style = "--" if alpha < 0.0 else "-"
        axes[0].plot(
            time,
            position,
            label=fr"$\alpha={alpha:g}$",
            color=colors[abs(alpha)],
            linestyle=style,
        )
        axes[1].plot(
            time,
            acceleration,
            label=fr"$\alpha={alpha:g}$",
            color=colors[abs(alpha)],
            linestyle=style,
        )

    axes[0].set_ylabel(r"$x(t)$")
    axes[0].set_title(fr"$x(t)$ — {plot_title}")
    axes[1].set_xlabel(r"$t$")
    axes[1].set_ylabel(r"$u(t)=\ddot{x}(t)$")
    axes[1].set_title(r"$u(t)=\ddot{x}(t)$")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=min(6, len(labels)),
        frameon=False,
        fontsize=8.5,
        columnspacing=1.0,
        labelspacing=0.4,
    )
    figure.tight_layout(rect=(0, 0.27, 1, 0.98))
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def run_convergence_experiment(reference):
    alpha = 10.0
    reference_steps = BASE_STEPS
    rows = []
    previous_error = None

    for steps in [128, 256, 512, 1024, reference_steps]:
        if steps == reference_steps:
            trajectory = reference
            solve_time = 0.0
        else:
            data_file = DATA_DIR / f"convergence_alpha10_N{steps}.csv"
            metadata, trajectory = run_solver(alpha, steps, data_file)
            solve_time = float(metadata["solve_time_ms"])

        stride = reference_steps // steps
        error = max(
            abs(trajectory[index]["x"] - reference[index * stride]["x"])
            for index in range(steps + 1)
        )
        ratio = previous_error / error if previous_error is not None and error > 0.0 else 0.0
        order = math.log(ratio, 2.0) if ratio > 0.0 else 0.0
        rows.append(
            {
                "steps": steps,
                "step_size": math.pi / (2.0 * steps),
                "max_position_difference": error,
                "error_ratio": ratio,
                "estimated_order": order,
                "solve_time_ms": solve_time,
            }
        )
        previous_error = error

    write_csv(
        TAB_DIR / "convergence.csv",
        [
            "steps",
            "step_size",
            "max_position_difference",
            "error_ratio",
            "estimated_order",
            "solve_time_ms",
        ],
        rows,
    )
    write_convergence_table(rows)

    figure, axis = plt.subplots(figsize=(7.5, 5.0))
    plot_rows = [row for row in rows if row["max_position_difference"] > 0.0]
    axis.semilogx(
        [row["step_size"] for row in plot_rows],
        [row["max_position_difference"] for row in plot_rows],
        marker="o",
        label=r"$\alpha=10$",
    )
    axis.set_xlabel(r"Шаг $h$")
    axis.set_ylabel(r"$\max |x_h-x_{\mathrm{ref}}|$")
    axis.set_title("Сходимость метода Рунге—Кутты 4-го порядка")
    axis.legend()
    figure.savefig(FIG_DIR / "convergence.png", dpi=180)
    plt.close(figure)


def run_residual_tolerance_experiment(reference_solutions):
    rows = []
    with tempfile.TemporaryDirectory(prefix="shooting-tolerance-") as temp_dir:
        temp_dir = Path(temp_dir)
        for alpha in ALPHA_VALUES:
            reference_metadata, reference_trajectory = reference_solutions[alpha]
            reference_acceleration = float(reference_metadata["initial_acceleration"])
            reference_jerk = float(reference_metadata["initial_jerk"])
            reference_objective = float(reference_metadata["objective"])

            for tolerance in RESIDUAL_TOLERANCES:
                csv_file = temp_dir / f"alpha{alpha:g}_eps{tolerance:.0e}.csv"
                metadata, trajectory = run_solver(
                    alpha,
                    BASE_STEPS,
                    csv_file,
                    residual_tolerance=tolerance,
                )
                residual_inf = max(
                    abs(float(metadata["terminal_x_residual"])),
                    abs(float(metadata["terminal_acceleration_residual"])),
                )
                acceleration_difference = abs(
                    float(metadata["initial_acceleration"]) - reference_acceleration
                )
                jerk_difference = abs(
                    float(metadata["initial_jerk"]) - reference_jerk
                )
                objective_difference = abs(
                    float(metadata["objective"]) - reference_objective
                )
                position_difference = max(
                    abs(point["x"] - reference_point["x"])
                    for point, reference_point in zip(
                        trajectory, reference_trajectory
                    )
                )
                rows.append(
                    {
                        "alpha": alpha,
                        "epsilon": tolerance,
                        "epsilon_text": f"{tolerance:.0e}",
                        "residual_inf": residual_inf,
                        "initial_acceleration": float(metadata["initial_acceleration"]),
                        "initial_jerk": float(metadata["initial_jerk"]),
                        "acceleration_difference": acceleration_difference,
                        "jerk_difference": jerk_difference,
                        "objective_difference": objective_difference,
                        "position_difference": position_difference,
                        "newton_iterations": int(metadata["newton_iterations"]),
                    }
                )

    write_csv(
        TAB_DIR / "residual_tolerance.csv",
        [
            "alpha",
            "epsilon",
            "epsilon_text",
            "residual_inf",
            "initial_acceleration",
            "initial_jerk",
            "acceleration_difference",
            "jerk_difference",
            "objective_difference",
            "position_difference",
            "newton_iterations",
        ],
        rows,
    )

    table_lines = [
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"$\alpha$ & $\varepsilon$ & $\|\mathbf F\|_\infty$ & "
        r"$|s_1-s_{1,\rm ref}|$ & $|s_2-s_{2,\rm ref}|$ & "
        r"$\max|x-x_{\rm ref}|$ \\",
        r"\midrule",
    ]
    for row in rows:
        table_lines.append(
            f'{row["alpha"]:g} & '
            f'${row["epsilon"]:.0e}$ & '
            f'{row["residual_inf"]:.2e} & '
            f'{row["acceleration_difference"]:.2e} & '
            f'{row["jerk_difference"]:.2e} & '
            f'{row["position_difference"]:.2e} \\\\'
        )
    table_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "residual_tolerance.tex").write_text(
        "\n".join(table_lines) + "\n", encoding="utf-8"
    )

    figure, axes = plt.subplots(2, 2, figsize=(9.0, 7.0), sharex=True)
    for axis, alpha in zip(axes.flat, ALPHA_VALUES):
        alpha_rows = [row for row in rows if row["alpha"] == alpha]
        axis.semilogx(
            [row["epsilon"] for row in alpha_rows],
            [row["position_difference"] for row in alpha_rows],
            marker="o",
            linewidth=2.0,
        )
        axis.set_title(fr"$\alpha={alpha:g}$")
        axis.set_xlabel(r"$\varepsilon$")
        axis.set_ylabel(r"$\max |x-x_{\rm ref}|$")
        axis.grid(True, which="both", alpha=0.3)
    figure.suptitle("Влияние допустимой невязки Ньютона")
    figure.tight_layout()
    figure.savefig(FIG_DIR / "residual_tolerance.png", dpi=180)
    plt.close(figure)
    print("[OK] Проверена зависимость решения от допустимой невязки Ньютона.")


def compile_report():
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        print("[INFO] pdflatex не найден; LaTeX-отчет находится в report/report.tex.")
        return
    for _ in range(2):
        result = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory=report", "report/report.tex"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            log_path = REPORT_DIR / "report.log"
            log_text = (
                log_path.read_text(encoding="utf-8", errors="replace")
                if log_path.exists()
                else result.stdout + result.stderr
            )
            log_lines = log_text.splitlines()
            error_index = next(
                (index for index, line in enumerate(log_lines) if line.startswith("!")),
                None,
            )
            if error_index is not None:
                details = "\n".join(log_lines[error_index : error_index + 12])
            else:
                details = "\n".join(log_lines[-30:])
            raise RuntimeError(
                f"pdflatex завершился с кодом {result.returncode}. "
                f"Диагностика из {log_path}:\n{details}"
            )
    print("[OK] PDF-отчет собран: report/report.pdf")


def main(stability_only=False, skip_stability=False):
    ensure_directories()
    build_project()
    stability_outputs = [
        TAB_DIR / "initial_guess_stability.tex",
        TAB_DIR / "initial_guess_stability_note.tex",
        FIG_DIR / "initial_guess_stability.png",
    ]
    if skip_stability:
        missing_outputs = [path for path in stability_outputs if not path.exists()]
        if missing_outputs:
            missing_list = ", ".join(str(path.relative_to(ROOT_DIR)) for path in missing_outputs)
            raise FileNotFoundError(
                "Нельзя пропустить тест устойчивости: отсутствуют результаты "
                f"{missing_list}. Сначала выполните "
                "`python3 scripts/run_pipeline.py --stability-only`."
            )

    if stability_only:
        reference_solutions = {}
        with tempfile.TemporaryDirectory(prefix="shooting-reference-") as temp_dir:
            temp_dir = Path(temp_dir)
            for alpha in ALPHA_VALUES:
                csv_file = temp_dir / f"reference_alpha{alpha:g}.csv"
                reference_solutions[alpha] = run_solver(
                    alpha, BASE_STEPS, csv_file
                )
        run_extended_alpha_experiment(reference_solutions)
        run_initial_guess_stability_experiment(reference_solutions)
        run_residual_tolerance_experiment(reference_solutions)
        compile_report()
        return

    subprocess.run(
        ["python3", "scripts/check_all_tests.py"],
        cwd=ROOT_DIR,
        check=True,
    )

    results = []
    trajectories = {}
    reference_solutions = {}
    for alpha in ALPHA_VALUES:
        csv_file = DATA_DIR / f"trajectory_alpha{alpha:g}.csv"
        metadata, trajectory = run_solver(alpha, BASE_STEPS, csv_file)
        trajectories[alpha] = trajectory
        reference_solutions[alpha] = (metadata, trajectory)
        results.append(
            {
                "alpha": alpha,
                "initial_acceleration": float(metadata["initial_acceleration"]),
                "initial_jerk": float(metadata["initial_jerk"]),
                "objective": float(metadata["objective"]),
                "terminal_x_residual": float(metadata["terminal_x_residual"]),
                "terminal_acceleration_residual": float(
                    metadata["terminal_acceleration_residual"]
                ),
                "solve_time_ms": float(metadata["solve_time_ms"]),
                "newton_iterations": int(metadata["newton_iterations"]),
            }
        )
        print(
            f"[OK] alpha={alpha:g}: J={float(metadata['objective']):.10f}, "
            f"||F||inf={max(abs(float(metadata['terminal_x_residual'])), abs(float(metadata['terminal_acceleration_residual']))):.2e}"
        )

    write_results_table(results)
    run_extended_alpha_experiment(reference_solutions)
    run_convergence_experiment(trajectories[10.0])
    if skip_stability:
        print(
            "[INFO] Тест устойчивости начального приближения пропущен; "
            "в отчет включаются ранее сохраненные результаты."
        )
    else:
        run_initial_guess_stability_experiment(reference_solutions)
    run_residual_tolerance_experiment(reference_solutions)
    compile_report()
    print("\nГотово: данные — data/, таблицы — tables/, графики — figures/.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Сборка расчетов и отчета.")
    experiment_group = parser.add_mutually_exclusive_group()
    experiment_group.add_argument(
        "--stability-only",
        action="store_true",
        help="Выполнить только эксперимент устойчивости начальных параметров.",
    )
    experiment_group.add_argument(
        "--skip-stability",
        action="store_true",
        help="Пропустить длительный тест сетки начальных параметров.",
    )
    arguments = parser.parse_args()
    main(
        stability_only=arguments.stability_only,
        skip_stability=arguments.skip_stability,
    )
