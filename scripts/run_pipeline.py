#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import math
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
SOLVER_BIN = ROOT_DIR / "solver"
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
TAB_DIR = ROOT_DIR / "tables"
REPORT_DIR = ROOT_DIR / "report"
ALPHA_VALUES = [0.0, 0.1, 1.0, 10.0]
BASE_STEPS = 2048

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


def run_solver(alpha, steps, csv_file):
    result = subprocess.run(
        [
            str(SOLVER_BIN),
            "--alpha",
            str(alpha),
            "--steps",
            str(steps),
            "--out",
            str(csv_file),
        ],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Солвер завершился с кодом {result.returncode} "
            f"(alpha={alpha:g}, steps={steps}):\n{result.stderr}"
        )

    metadata = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            metadata[key] = value
    with csv_file.open(newline="", encoding="utf-8") as file:
        trajectory = [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]
    return metadata, trajectory


def write_csv(filename, fieldnames, rows):
    with filename.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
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
        r"\begin{table}[ht]",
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


def plot_trajectories(trajectories):
    figure, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), sharex=True)
    for alpha, trajectory in trajectories.items():
        time = [row["t"] for row in trajectory]
        position = [row["x"] for row in trajectory]
        acceleration = [row["ddx"] for row in trajectory]
        axes[0].plot(time, position, label=fr"$\alpha={alpha:g}$")
        axes[1].plot(time, acceleration, label=fr"$\alpha={alpha:g}$")

    axes[0].set_ylabel(r"$x(t)$")
    axes[0].set_title("Траектории экстремалей")
    axes[0].legend()
    axes[1].set_xlabel(r"$t$")
    axes[1].set_ylabel(r"$\ddot{x}(t)$")
    axes[1].set_title("Ускорение")
    figure.savefig(FIG_DIR / "trajectories.png", dpi=180)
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
    axis.loglog(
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


def compile_report():
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        print("[INFO] pdflatex не найден; LaTeX-отчет находится в report/report.tex.")
        return
    for _ in range(2):
        subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory=report", "report/report.tex"],
            cwd=ROOT_DIR,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print("[OK] PDF-отчет собран: report/report.pdf")


def main():
    ensure_directories()
    build_project()
    subprocess.run(
        ["python3", "scripts/check_all_tests.py"],
        cwd=ROOT_DIR,
        check=True,
    )

    results = []
    trajectories = {}
    for alpha in ALPHA_VALUES:
        csv_file = DATA_DIR / f"trajectory_alpha{alpha:g}.csv"
        metadata, trajectory = run_solver(alpha, BASE_STEPS, csv_file)
        trajectories[alpha] = trajectory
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
    plot_trajectories(trajectories)
    run_convergence_experiment(trajectories[10.0])
    compile_report()
    print("\nГотово: данные — data/, таблицы — tables/, графики — figures/.")


if __name__ == "__main__":
    main()
