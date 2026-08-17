#include "ipp.h"
#include <stdio.h>
#include <x86intrin.h>
#include "../common/Timer.hpp"

#define N_REPEAT 1000
#define ARRAY_SIZE 1600000

float serial(float *fArray)
{
    float temp[8];
    for (int i = 0; i < 8; i ++)
        temp[i] = 0.0;
    float mean = 0.0f, variance = 0.0f;

    for (int i = 0; i < ARRAY_SIZE; i+=8)
    {
        temp[0] += fArray[i];
        temp[1] += fArray[i + 1];
        temp[2] += fArray[i + 2];
        temp[3] += fArray[i + 3];
        temp[4] += fArray[i + 4];
        temp[5] += fArray[i + 5];
        temp[6] += fArray[i + 6];
        temp[7] += fArray[i + 7];
    }
    mean = ((temp[0] + temp[1]) + (temp[2] + temp[3])) + ((temp[4] + temp[5]) + (temp[6] + temp[7]));
    mean = mean / (float)ARRAY_SIZE;

    for (int i = 0; i < 8; i++)
        temp[i] = 0.0;
    for (int i = 0; i < ARRAY_SIZE; i += 8)
    {
        temp[0] += fArray[i] * fArray[i];
        temp[1] += fArray[i + 1] * fArray[i + 1];
        temp[2] += fArray[i + 2] * fArray[i + 2];
        temp[3] += fArray[i + 3] * fArray[i + 3];
        temp[4] += fArray[i + 4] * fArray[i + 4];
        temp[5] += fArray[i + 5] * fArray[i + 5];
        temp[6] += fArray[i + 6] * fArray[i + 6];
        temp[7] += fArray[i + 7] * fArray[i + 7];
    }
    variance = ((temp[0] + temp[1]) + (temp[2] + temp[3])) + ((temp[4] + temp[5]) + (temp[6] + temp[7]));
    return variance / (float)ARRAY_SIZE - mean * mean;
}

float parallel(float *fArray)
{
    __m256 vec;
    __m256 sum = _mm256_setzero_ps();
    int stride = 8;

    for (long i = 0; i <= ARRAY_SIZE - stride; i += stride)
    {
        vec = _mm256_loadu_ps(&fArray[i]);
        sum = _mm256_add_ps(sum, vec);
    }

    sum = _mm256_hadd_ps(sum, sum);
    sum = _mm256_hadd_ps(sum, sum);
    sum = _mm256_add_ps(sum, _mm256_permute2f128_ps(sum, sum, 0x01));
    float mean = _mm256_cvtss_f32(sum) / (float)ARRAY_SIZE;

    sum = _mm256_setzero_ps();
    for (long i = 0; i <= ARRAY_SIZE - stride; i += stride)
    {
        vec = _mm256_loadu_ps(&fArray[i]);
        vec = _mm256_mul_ps(vec, vec);
        sum = _mm256_add_ps(sum, vec);
    }

    sum = _mm256_hadd_ps(sum, sum);
    sum = _mm256_hadd_ps(sum, sum);
    sum = _mm256_add_ps(sum, _mm256_permute2f128_ps(sum, sum, 0x01));

    return _mm256_cvtss_f32(sum) / (float)ARRAY_SIZE - mean * mean;
}

int main()
{
    float serialResult, parallelResult;
    float fArray[ARRAY_SIZE];
    Timer timer;

    if (!fArray)
    {
        printf("Memory allocation error!!\n");
        return 1;
    }
    for (size_t i = 0; i < N_REPEAT / 2; i++)
    {
        for (long j = 0; j < ARRAY_SIZE; j++)
            fArray[j] = static_cast<float>(rand()) / (static_cast<float>(RAND_MAX / 100.0));
        timer.startTime();
        parallelResult = parallel(fArray);
        timer.endParallel();

        timer.startTime();
        serialResult = serial(fArray);
        timer.endSerial();
        if (parallelResult != serialResult)
        {
            printf("\n🚨 Mismatch Detected!\n");
            printf("Parallel Result: %.10f\n", parallelResult);
            printf("Serial Result:   %.10f\n", serialResult);
        }
    }

    for (size_t i = 0; i < N_REPEAT / 2; i++)
    {
        for (long j = 0; j < ARRAY_SIZE; j++)
            fArray[j] = static_cast<float>(rand()) / (static_cast<float>(RAND_MAX / 100.0));
        timer.startTime();
        serialResult = serial(fArray);
        timer.endSerial();

        timer.startTime();
        parallelResult = parallel(fArray);
        timer.endParallel();
        if (parallelResult != serialResult)
        {
            printf("\n🚨 Mismatch Detected!\n");
            printf("Parallel Result: %.10f\n", parallelResult);
            printf("Serial Result:   %.10f\n", serialResult);
        }
    }
    timer.report();
    return 0;
}
