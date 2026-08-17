#pragma once
#include "ipp.h"
#include <numeric>
#include <vector>
#include <algorithm>
#include <cmath>
#include <stdio.h>

class Timer
{
public:
    Timer();

    void startTime();
    void endSerial();
    void endParallel();
    void report() const;

private:
    int repetitions_;

    Ipp64u clockCycle_;
    std::vector<double> serialClocks_;
    std::vector<double> parallelClocks_;
    bool newSerial;
    bool newParallel;
    const double Z_SCORE_95_PERCENT = 1.96;
};