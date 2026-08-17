#include "Timer.hpp"

Timer::Timer()
    : clockCycle_(0)
{
}

void Timer::startTime()
{
    clockCycle_ = ippGetCpuClocks();
}

void Timer::endSerial()
{
    serialClocks_.push_back(ippGetCpuClocks() - clockCycle_);
}

void Timer::endParallel()
{
    parallelClocks_.push_back(ippGetCpuClocks() - clockCycle_);
}

void Timer::report() const
{
    std::vector<double> speedups_;
    double totalSerialClocks = 0.0;
    double totalParallelClocks = 0.0;

    for (size_t i = 0; i < std::min(serialClocks_.size(), parallelClocks_.size()); i++)
    {
        totalSerialClocks += serialClocks_[i];
        totalParallelClocks += parallelClocks_[i];
        speedups_.push_back((double)serialClocks_[i] / (double)parallelClocks_[i]);
    }
    size_t N_speedups = speedups_.size();
    // Average
    double sum = std::accumulate(speedups_.begin(), speedups_.end(), 0.0);
    double mean = sum / N_speedups;

    // Min/Max
    double min_val = *std::min_element(speedups_.begin(), speedups_.end());
    double max_val = *std::max_element(speedups_.begin(), speedups_.end());

    // Median
    std::vector<double> sorted_speedups = speedups_;
    std::sort(sorted_speedups.begin(), sorted_speedups.end());

    double median_val;
    if (N_speedups % 2 != 0)
    {
        median_val = sorted_speedups[N_speedups / 2];
    }
    else
    {
        double middle1 = sorted_speedups[N_speedups / 2 - 1];
        double middle2 = sorted_speedups[N_speedups / 2];
        median_val = (middle1 + middle2) / 2.0;
    }

    // STD Dev
    double sq_diff_sum = 0.0;
    for (double x : speedups_)
        sq_diff_sum += (x - mean) * (x - mean);
    double std_dev = std::sqrt(sq_diff_sum / speedups_.size());

    // Confidence Interval
    double standard_error = std_dev / std::sqrt((double)N_speedups);
    double margin_of_error = Z_SCORE_95_PERCENT * standard_error;

    double ci_lower = mean - margin_of_error;
    double ci_upper = mean + margin_of_error;

    printf("Total Measured Iterations:  %d\n", (int)N_speedups);
    printf("Average Serial CPU Clocks:   %.0f\n", totalSerialClocks / serialClocks_.size());
    printf("Average Parallel CPU Clocks: %.0f\n", totalParallelClocks / parallelClocks_.size());

    printf("\n--- Speedup Statistics ---\n");
    printf("%-30s %.2f\n", "Average Speedup:", mean);
    printf("%-30s %.2f\n", "Median Speedup:", median_val);
    printf("%-25s [%.2f, %.2f]\n", "95%% Confidence Interval:", ci_lower, ci_upper);
    printf("%-30s %.2f\n", "Std Dev Speedup:", std_dev);
    printf("%-30s %.2f\n", "Maximum Speedup:", max_val);
    printf("%-30s %.2f\n", "Minimum Speedup:", min_val);
}