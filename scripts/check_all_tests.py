#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import math
import subprocess
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SOLVER_BIN = ROOT_DIR / "solver"
PARAMETERS = [0.0, 0.1, 1.0, 10.0]


def build_project():
    subprocess.run(["make"], cwd=ROOT_DIR, check=True)


def run_solver(alpha, steps, initial_guess=None, residual_tolerance=None):
    with tempfile.TemporaryDirectory(prefix="shooting-test-") as temp_dir:
        csv_file = Path(temp_dir) / "trajectory.csv"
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
            raise RuntimeError(
                f"Солвер завершился с кодом {result.returncode}:\n{result.stderr}"
            )

        with csv_file.open(newline="", encoding="utf-8") as file:
            trajectory = [
                {key: float(value) for key, value in row.items()}
                for row in csv.DictReader(file)
            ]
        return trajectory


def analytic_alpha_zero(t):
    final_time = math.pi / 2.0
    jerk0 = 3.0 * (5.0 * final_time**4 / 48.0 + 2.0 * final_time - 1.0) / final_time**3
    acceleration0 = final_time**2 / 4.0 - jerk0 * final_time
    return {
        "x": -t**4 / 48.0 + jerk0 * t**3 / 6.0 + acceleration0 * t**2 / 2.0 + 2.0 * t,
        "dx": -t**3 / 12.0 + jerk0 * t**2 / 2.0 + acceleration0 * t + 2.0,
        "ddx": -t**2 / 4.0 + jerk0 * t + acceleration0,
        "dddx": -t / 2.0 + jerk0,
    }


def check_finite_values(trajectory, alpha):
    if len(trajectory) < 17:
        raise AssertionError(f"Слишком мало узлов для alpha={alpha}.")
    for row in trajectory:
        if not all(math.isfinite(value) for value in row.values()):
            raise AssertionError(f"Нечисловое значение в траектории alpha={alpha}.")

    start = trajectory[0]
    end = trajectory[-1]
    if abs(start["x"]) > 1e-13 or abs(start["dx"] - 2.0) > 1e-13:
        raise AssertionError(f"Нарушены начальные условия для alpha={alpha}.")
    if abs(end["x"] - 1.0) > 1e-8 or abs(end["ddx"]) > 1e-8:
        raise AssertionError(f"Нарушены граничные условия для alpha={alpha}.")


def check_alpha_zero_exact_solution(trajectory):
    max_error = 0.0
    for row in trajectory:
        expected = analytic_alpha_zero(row["t"])
        for column, exact_value in expected.items():
            max_error = max(max_error, abs(row[column] - exact_value))
    if max_error > 1e-9:
        raise AssertionError(f"Ошибка точного решения при alpha=0: {max_error:.3e}.")
    print(f"[OK] alpha=0: точное полиномиальное решение, max error={max_error:.3e}")


def check_custom_initial_guess():
    final_time = math.pi / 2.0
    jerk = 3.0 * (
        5.0 * final_time**4 / 48.0 + 2.0 * final_time - 1.0
    ) / final_time**3
    acceleration = final_time**2 / 4.0 - jerk * final_time
    trajectory = run_solver(
        0.0,
        512,
        initial_guess=(acceleration * 1.05, jerk * 0.95),
    )
    check_finite_values(trajectory, 0.0)
    print("[OK] заданное начальное приближение уточняется при alpha=0")


def check_mesh_convergence():
    reference = run_solver(10.0, 2048)
    errors = []
    for steps in [128, 256, 512, 1024]:
        coarse = run_solver(10.0, steps)
        stride = 2048 // steps
        error = max(
            abs(coarse[index]["x"] - reference[index * stride]["x"])
            for index in range(steps + 1)
        )
        errors.append(error)

    if not all(errors[i + 1] < errors[i] for i in range(len(errors) - 1)):
        raise AssertionError(f"Сетка не демонстрирует сходимость: {errors}")
    print("[OK] alpha=10: ошибка траектории убывает при сгущении сетки")


def check_residual_tolerance():
    reference = run_solver(10.0, 2048)
    relaxed = run_solver(10.0, 2048, residual_tolerance=1e-6)
    max_position_difference = max(
        abs(coarse["x"] - fine["x"])
        for coarse, fine in zip(relaxed, reference)
    )
    if max_position_difference > 1e-5:
        raise AssertionError(
            "При eps=1e-6 изменилась траектория: "
            f"max difference={max_position_difference:.3e}"
        )
    print(
        "[OK] eps=1e-6: решение близко к eps=1e-10, "
        f"max |dx|={max_position_difference:.3e}"
    )


def check_alpha_sign_symmetry():
    positive = run_solver(1.0, 512)
    negative = run_solver(-1.0, 512)
    max_difference = max(
        abs(positive[index][key] - negative[index][key])
        for index in range(len(positive))
        for key in ["x", "dx", "ddx", "dddx", "cumulative_objective"]
    )
    if max_difference > 1e-10:
        raise AssertionError(
            "Решения для alpha=1 и alpha=-1 не совпадают: "
            f"max difference={max_difference:.3e}"
        )
    print(
        "[OK] alpha=-1 и alpha=1 дают одинаковые траектории, "
        f"max difference={max_difference:.3e}"
    )


def check_invalid_residual_tolerance():
    result = subprocess.run(
        [str(SOLVER_BIN), "--alpha", "1", "--residual-tolerance", "0"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        raise AssertionError("Солвер принял нулевую допустимую невязку.")
    print("[OK] неположительная допустимая невязка отклоняется")


def main():
    build_project()
    trajectories = {}
    for alpha in PARAMETERS:
        trajectory = run_solver(alpha, 512)
        check_finite_values(trajectory, alpha)
        trajectories[alpha] = trajectory
        print(f"[OK] alpha={alpha:g}: граничные условия выполнены")

    check_alpha_zero_exact_solution(trajectories[0.0])
    check_custom_initial_guess()
    check_mesh_convergence()
    check_residual_tolerance()
    check_alpha_sign_symmetry()
    check_invalid_residual_tolerance()
    print("\nВсе проверки пройдены.")


if __name__ == "__main__":
    main()
