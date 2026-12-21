#include "shooting.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void print_help() {
    std::cout << "Использование: ./solver [опции]\n"
              << "Опции:\n"
              << "  --alpha <double> Параметр задачи (alpha >= 0; по умолчанию: 0.0)\n"
              << "  --steps <int>    Число шагов интегрирования RK4 (по умолчанию: 2048)\n"
              << "  --out <path>     Путь к выходному CSV-файлу (по умолчанию: output.csv)\n"
              << "  --help           Показать эту справку\n";
}

double parse_double(const std::string& text, const std::string& name) {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value)) {
        throw std::invalid_argument("Некорректное значение параметра " + name + ".");
    }
    return value;
}

int parse_int(const std::string& text, const std::string& name) {
    std::size_t consumed = 0;
    const int value = std::stoi(text, &consumed);
    if (consumed != text.size()) {
        throw std::invalid_argument("Некорректное значение параметра " + name + ".");
    }
    return value;
}

} // namespace

int main(int argc, char* argv[]) {
    double alpha = 0.0;
    int steps = 2048;
    std::string out_filename = "output.csv";

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help") {
                print_help();
                return 0;
            }
            if (i + 1 >= argc) {
                throw std::invalid_argument("Для параметра " + arg + " не задано значение.");
            }

            const std::string value = argv[++i];
            if (arg == "--alpha") {
                alpha = parse_double(value, arg);
            } else if (arg == "--steps") {
                steps = parse_int(value, arg);
            } else if (arg == "--out") {
                out_filename = value;
            } else {
                throw std::invalid_argument("Неизвестный параметр: " + arg);
            }
        }

        const SolveResult result = solve_problem(steps, alpha);
        save_to_csv(result, out_filename);

        std::cout << std::setprecision(16)
                  << "Расчет завершен успешно.\n"
                  << "alpha=" << result.alpha << '\n'
                  << "steps=" << steps << '\n'
                  << "initial_acceleration=" << result.initial_acceleration << '\n'
                  << "initial_jerk=" << result.initial_jerk << '\n'
                  << "objective=" << result.objective << '\n'
                  << "terminal_x_residual=" << result.terminal_x_residual << '\n'
                  << "terminal_acceleration_residual="
                  << result.terminal_acceleration_residual << '\n'
                  << "newton_iterations=" << result.newton_iterations << '\n'
                  << "continuation_steps=" << result.continuation_steps << '\n'
                  << "solve_time_ms=" << result.solve_time_ms << '\n'
                  << "csv=" << out_filename << '\n';
    } catch (const std::exception& error) {
        std::cerr << "ОШИБКА: " << error.what() << '\n';
        print_help();
        return 1;
    }

    return 0;
}
