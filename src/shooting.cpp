#include "shooting.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFinalTime = kPi / 2.0;
constexpr int kMaxNewtonIterations = 30;

using State = std::array<double, 5>;

class IntegrationFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct IntegrationResult {
    State final_state;
    std::vector<TrajectoryPoint> trajectory;
};

struct Residual {
    double position;
    double terminal_acceleration;

    double norm() const {
        return std::hypot(position, terminal_acceleration);
    }
};

struct ShootingParameters {
    double acceleration;
    double jerk;
};

struct NewtonResult {
    ShootingParameters parameters;
    int iterations;
};

State derivative(const State& y, double alpha) {
    const double x = y[0];
    const double acceleration = y[2];
    const double alpha_x = alpha * x;

    return {
        y[1],
        y[2],
        y[3],
        (alpha_x * std::sin(alpha_x) - std::cos(alpha_x)) / 2.0,
        acceleration * acceleration + x * std::cos(alpha_x)
    };
}

State add_scaled(const State& y, const State& k, double scale) {
    State result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = y[i] + scale * k[i];
    }
    return result;
}

State rk4_step(const State& y, double h, double alpha) {
    const State k1 = derivative(y, alpha);
    const State k2 = derivative(add_scaled(y, k1, h / 2.0), alpha);
    const State k3 = derivative(add_scaled(y, k2, h / 2.0), alpha);
    const State k4 = derivative(add_scaled(y, k3, h), alpha);

    State result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = y[i] + h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
        if (!std::isfinite(result[i])) {
            throw IntegrationFailure(
                "Интегрирование разошлось: получено нечисловое значение.");
        }
    }
    return result;
}

IntegrationResult integrate(
    double alpha,
    const ShootingParameters& parameters,
    int steps,
    bool save_trajectory
) {
    const double h = kFinalTime / static_cast<double>(steps);
    State y{0.0, 2.0, parameters.acceleration, parameters.jerk, 0.0};
    IntegrationResult result{y, {}};

    if (save_trajectory) {
        result.trajectory.reserve(static_cast<std::size_t>(steps) + 1);
        result.trajectory.push_back({0.0, y});
    }

    for (int i = 0; i < steps; ++i) {
        y = rk4_step(y, h, alpha);
        if (save_trajectory) {
            result.trajectory.push_back({static_cast<double>(i + 1) * h, y});
        }
    }

    result.final_state = y;
    return result;
}

Residual evaluate_residual(
    double alpha,
    const ShootingParameters& parameters,
    int steps
) {
    const State terminal = integrate(alpha, parameters, steps, false).final_state;
    return {terminal[0] - 1.0, terminal[2]};
}

ShootingParameters initial_guess() {
    const double t = kFinalTime;
    const double jerk = 3.0 * (5.0 * std::pow(t, 4) / 48.0 + 2.0 * t - 1.0) /
                        std::pow(t, 3);
    const double acceleration = t * t / 4.0 - jerk * t;
    return {acceleration, jerk};
}

NewtonResult correct_shooting_parameters(
    double alpha,
    ShootingParameters parameters,
    int steps,
    double residual_tolerance
) {
    int iterations = 0;
    for (; iterations < kMaxNewtonIterations; ++iterations) {
        const Residual current = evaluate_residual(alpha, parameters, steps);
        if (current.norm() <= residual_tolerance) {
            return {parameters, iterations};
        }

        const double eps_acc = 1e-5 * (1.0 + std::abs(parameters.acceleration));
        const double eps_jerk = 1e-5 * (1.0 + std::abs(parameters.jerk));
        const Residual acc_plus = evaluate_residual(
            alpha, {parameters.acceleration + eps_acc, parameters.jerk}, steps);
        const Residual acc_minus = evaluate_residual(
            alpha, {parameters.acceleration - eps_acc, parameters.jerk}, steps);
        const Residual jerk_plus = evaluate_residual(
            alpha, {parameters.acceleration, parameters.jerk + eps_jerk}, steps);
        const Residual jerk_minus = evaluate_residual(
            alpha, {parameters.acceleration, parameters.jerk - eps_jerk}, steps);

        const double j00 = (acc_plus.position - acc_minus.position) / (2.0 * eps_acc);
        const double j10 = (acc_plus.terminal_acceleration -
                            acc_minus.terminal_acceleration) / (2.0 * eps_acc);
        const double j01 = (jerk_plus.position - jerk_minus.position) / (2.0 * eps_jerk);
        const double j11 = (jerk_plus.terminal_acceleration -
                            jerk_minus.terminal_acceleration) / (2.0 * eps_jerk);
        const double determinant = j00 * j11 - j01 * j10;

        if (!std::isfinite(determinant) || std::abs(determinant) < 1e-14) {
            throw std::runtime_error("Якобиан системы пристрелки вырожден.");
        }

        const double delta_acc =
            (-current.position * j11 + j01 * current.terminal_acceleration) / determinant;
        const double delta_jerk =
            (-j00 * current.terminal_acceleration + j10 * current.position) / determinant;

        bool improved = false;
        double scale = 1.0;
        for (int line_search = 0; line_search < 14; ++line_search, scale *= 0.5) {
            const ShootingParameters candidate{
                parameters.acceleration + scale * delta_acc,
                parameters.jerk + scale * delta_jerk
            };

            try {
                const Residual candidate_residual =
                    evaluate_residual(alpha, candidate, steps);
                if (candidate_residual.norm() < current.norm()) {
                    parameters = candidate;
                    improved = true;
                    break;
                }
            } catch (const IntegrationFailure&) {
            }
        }

        if (!improved) {
            throw std::runtime_error("Метод Ньютона не уменьшил невязку пристрелки.");
        }
    }

    const Residual final_residual = evaluate_residual(alpha, parameters, steps);
    if (final_residual.norm() > residual_tolerance) {
        throw std::runtime_error("Метод Ньютона превысил максимальное число итераций.");
    }
    return {parameters, iterations};
}

} // namespace

SolveResult solve_problem(
    int steps,
    double alpha,
    std::optional<std::array<double, 2>> initial_parameters,
    double residual_tolerance
) {
    if (steps < 16 || steps > 200000) {
        throw std::invalid_argument("Число шагов должно быть в диапазоне [16, 200000].");
    }
    if (!std::isfinite(alpha)) {
        throw std::invalid_argument("Параметр alpha должен быть конечным.");
    }
    if (!std::isfinite(residual_tolerance) || residual_tolerance <= 0.0) {
        throw std::invalid_argument("Допустимая невязка должна быть положительной.");
    }
    if (initial_parameters.has_value() &&
        (!std::isfinite((*initial_parameters)[0]) ||
         !std::isfinite((*initial_parameters)[1]))) {
        throw std::invalid_argument("Начальные параметры пристрелки должны быть конечными.");
    }

    const auto start_time = std::chrono::steady_clock::now();
    ShootingParameters parameters = initial_guess();
    if (initial_parameters.has_value()) {
        parameters = {(*initial_parameters)[0], (*initial_parameters)[1]};
    }
    int total_newton_iterations = 0;
    int continuation_steps = 0;
    double current_alpha = 0.0;
    const double target_alpha = std::abs(alpha);
    double alpha_step = std::min(0.25, target_alpha);

    if (alpha == 0.0 && initial_parameters.has_value()) {
        const NewtonResult corrected =
            correct_shooting_parameters(
                alpha, parameters, steps, residual_tolerance);
        parameters = corrected.parameters;
        total_newton_iterations += corrected.iterations;
        ++continuation_steps;
    }

    while (current_alpha < target_alpha - 1e-14) {
        const double next_alpha = std::min(target_alpha, current_alpha + alpha_step);
        try {
            const NewtonResult corrected =
                correct_shooting_parameters(
                    next_alpha, parameters, steps, residual_tolerance);
            parameters = corrected.parameters;
            total_newton_iterations += corrected.iterations;
            ++continuation_steps;
            current_alpha = next_alpha;
            alpha_step = std::min(0.25, alpha_step * 1.5);
        } catch (const std::runtime_error&) {
            alpha_step *= 0.5;
            if (alpha_step < 1e-5) {
                throw;
            }
        }
    }

    const IntegrationResult integration = integrate(alpha, parameters, steps, true);
    const State& terminal = integration.final_state;
    const auto end_time = std::chrono::steady_clock::now();
    const double solve_time_ms =
        std::chrono::duration<double, std::milli>(end_time - start_time).count();

    return {
        alpha,
        parameters.acceleration,
        parameters.jerk,
        terminal[4],
        terminal[0] - 1.0,
        terminal[2],
        solve_time_ms,
        total_newton_iterations,
        continuation_steps,
        integration.trajectory
    };
}

void save_to_csv(const SolveResult& result, const std::string& filename) {
    std::ofstream output(filename);
    if (!output) {
        throw std::runtime_error("Не удалось открыть выходной CSV-файл: " + filename);
    }

    output << "t,x,dx,ddx,dddx,cumulative_objective\n";
    output << std::setprecision(17);
    for (const TrajectoryPoint& point : result.trajectory) {
        output << point.t;
        for (double value : point.y) {
            output << ',' << value;
        }
        output << '\n';
    }
    if (!output) {
        throw std::runtime_error("Ошибка записи CSV-файла: " + filename);
    }
}
