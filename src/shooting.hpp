#ifndef SHOOTING_HPP
#define SHOOTING_HPP

#include <array>
#include <optional>
#include <string>
#include <vector>

struct TrajectoryPoint {
    double t;
    std::array<double, 5> y;
};

struct SolveResult {
    double alpha;
    double initial_acceleration;
    double initial_jerk;
    double objective;
    double terminal_x_residual;
    double terminal_acceleration_residual;
    double solve_time_ms;
    int newton_iterations;
    int continuation_steps;
    std::vector<TrajectoryPoint> trajectory;
};

SolveResult solve_problem(
    int steps,
    double alpha,
    std::optional<std::array<double, 2>> initial_parameters = std::nullopt,
    double residual_tolerance = 1e-10
);
void save_to_csv(const SolveResult& result, const std::string& filename);

#endif
