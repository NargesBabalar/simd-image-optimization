#include "ipp.h"
#include <stdio.h>
#include <x86intrin.h>
#include "../common/Timer.hpp"

#define N_REPEAT 100000
#define BATCH_SIZE 32
#define N_IN 8
#define N_HIDDEN 16
#define N_OUT 8

void serial(const float input[][N_IN], float in_h[][N_HIDDEN], float h_out[][N_OUT], float output[][N_OUT])
{
    float temp = 0;
    float in_h_w[N_HIDDEN][N_IN];
    float h_out_w[N_OUT][N_HIDDEN];
    for (int i = 0; i < N_IN; i++)
        for (int j = 0; j < N_HIDDEN; j++)
            in_h_w[j][i] = in_h[i][j];

    for (int i = 0; i < N_HIDDEN; i++)
        for (int j = 0; j < N_OUT; j++)
            h_out_w[j][i] = h_out[i][j];
            
    float tempArray[8];
    float prod[BATCH_SIZE][N_HIDDEN];
    for (int i = 0; i < BATCH_SIZE; i++)
        for (int j = 0; j < N_HIDDEN; j++)
        {
            for (size_t k = 0; k < 8; k++)
                tempArray[k] = 0;
            for (int k = 0; k < N_IN; k++)
                tempArray[k%8] += (double)input[i][k] * (double)in_h_w[j][k];
            temp = ((tempArray[0] + tempArray[1]) + (tempArray[2] + tempArray[3])) + 
                    ((tempArray[4] + tempArray[5]) + (tempArray[6] + tempArray[7]));
            prod[i][j] = (temp > 0) ? temp : 0;
        }

    for (int i = 0; i < BATCH_SIZE; i++)
        for (int j = 0; j < N_OUT; j++)
        {
            for (size_t k = 0; k < 8; k++)
                tempArray[k] = 0;
            for (int k = 0; k < N_HIDDEN; k++) 
                tempArray[k % 8] += (double)prod[i][k] * (double)h_out_w[j][k];
            temp = ((tempArray[0] + tempArray[1]) + (tempArray[2] + tempArray[3])) +
                   ((tempArray[4] + tempArray[5]) + (tempArray[6] + tempArray[7]));
            output[i][j] = temp;
        }
}

void parallel(const float input[][N_IN], float in_h[][N_HIDDEN], float h_out[][N_OUT], float output[][N_OUT])
{
    float in_h_w[N_HIDDEN][N_IN];
    float h_out_w[N_OUT][N_HIDDEN];
    __m256 temp, const0 = _mm256_setzero_ps();
    float tempArray[8];
    for (int i = 0; i < N_IN; i++)
        for (int j = 0; j < N_HIDDEN; j+=8)
        {
            temp = _mm256_loadu_ps(&in_h[i][j]);
            _mm256_storeu_ps(tempArray, temp);
            for (size_t k = 0; k < 8; k++)
                in_h_w[j+k][i] = tempArray[k];
        }

    for (int i = 0; i < N_HIDDEN; i++)
        for (int j = 0; j < N_OUT; j += 8)
        {
            temp = _mm256_loadu_ps(&h_out[i][j]);
            _mm256_storeu_ps(tempArray, temp);
            for (size_t k = 0; k < 8; k++)
                h_out_w[j+k][i] = tempArray[k];
        }

    float prod[BATCH_SIZE][N_HIDDEN];
    for (int i = 0; i < BATCH_SIZE; i++)
        for (int j = 0; j < N_HIDDEN; j++)
        {
            temp = _mm256_setzero_ps();
            for (int k = 0; k < N_IN; k+=8)
                temp = _mm256_fmadd_ps(_mm256_loadu_ps(&input[i][k]), _mm256_loadu_ps(&in_h_w[j][k]), temp);

            temp = _mm256_hadd_ps(temp, temp);
            temp = _mm256_hadd_ps(temp, temp);
            temp = _mm256_add_ps(temp, _mm256_permute2f128_ps(temp, temp, 0x01));
            prod[i][j] = _mm256_cvtss_f32(_mm256_max_ps(temp, const0));
        }

    for (int i = 0; i < BATCH_SIZE; i++)
        for (int j = 0; j < N_OUT; j++)
        {
            temp = _mm256_setzero_ps();
            for (int k = 0; k < N_HIDDEN; k += 8)
                temp = _mm256_fmadd_ps(_mm256_loadu_ps(&prod[i][k]), _mm256_loadu_ps(&h_out_w[j][k]), temp);

            temp = _mm256_hadd_ps(temp, temp);
            temp = _mm256_hadd_ps(temp, temp);
            temp = _mm256_add_ps(temp, _mm256_permute2f128_ps(temp, temp, 0x01));
            output[i][j] = _mm256_cvtss_f32(temp);
        }
}

void randomize_arrays(float input[][N_IN], float in_h[][N_HIDDEN], float h_out[][N_OUT])
{
    for (size_t i = 0; i < BATCH_SIZE; i++)
        for (size_t j = 0; j < N_IN; j++)
            input[i][j] = static_cast<float>(rand()) / (static_cast<float>(RAND_MAX / 100.0));
    for (size_t i = 0; i < N_IN; i++)
        for (size_t j = 0; j < N_HIDDEN; j++)
            in_h[i][j] = static_cast<float>(rand()) / (static_cast<float>(RAND_MAX / 100.0));
    for (size_t i = 0; i < N_HIDDEN; i++)
        for (size_t j = 0; j < N_OUT; j++)
            h_out[i][j] = static_cast<float>(rand()) / (static_cast<float>(RAND_MAX / 100.0));
}

int main()
{
    Timer timer;
    float input[BATCH_SIZE][N_IN];
    float in_h_w[N_IN][N_HIDDEN];
    float h_out_w[N_HIDDEN][N_OUT];
    float output_ser[BATCH_SIZE][N_OUT];
    float output_par[BATCH_SIZE][N_OUT];

    for (size_t i = 0; i < N_REPEAT / 2; i++)
    {
        randomize_arrays(input, in_h_w, h_out_w);
        timer.startTime();
        parallel(input, in_h_w, h_out_w, output_ser);
        timer.endParallel();

        timer.startTime();
        serial(input, in_h_w, h_out_w, output_par);
        timer.endSerial();

        for (size_t i = 0; i < BATCH_SIZE; i++)
            for (size_t j = 0; j < N_OUT; j++)
                if (output_ser[i][j] != output_par[i][j])
                {
                    printf("\n🚨 Mismatch Detected!\n");
                    printf("Parallel Result: %.10f\n", output_par[i][j]);
                    printf("Serial Result:   %.10f\n", output_ser[i][j]);
                }

    }

    for (size_t i = 0; i < N_REPEAT / 2; i++)
    {
        randomize_arrays(input, in_h_w, h_out_w);
        timer.startTime();
        serial(input, in_h_w, h_out_w, output_ser);
        timer.endSerial();

        timer.startTime();
        parallel(input, in_h_w, h_out_w, output_par);
        timer.endParallel();

        for (size_t i = 0; i < BATCH_SIZE; i++)
            for (size_t j = 0; j < N_OUT; j++)
                if (output_ser[i][j] != output_par[i][j])
                {
                    printf("\n🚨 Mismatch Detected!\n");
                    printf("Parallel Result: %.10f\n", output_par[i][j]);
                    printf("Serial Result:   %.10f\n", output_ser[i][j]);
                }
       
    }
    timer.report();
    return 0;
}
