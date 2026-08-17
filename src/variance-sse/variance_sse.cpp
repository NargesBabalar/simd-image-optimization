#include <iostream>
#include <cstdint>
#include <x86intrin.h> 
#include <ctime>   
#include <iomanip>
#include <immintrin.h> 
#include <iomanip>


static inline unsigned long long rdtsc_now() {
    return __rdtsc(); 
}
float mean4(const float* X, int N) {
    float s0=0.0f, s1=0.0f, s2=0.0f, s3=0.0f;
    int i = 0;
    for (; i + 3 < N; i += 4) {
        s0 += X[i+0];
        s1 += X[i+1];
        s2 += X[i+2];
        s3 += X[i+3];
    }
    int r = N - i;
    if (r >= 1) s0 += X[i+0];
    if (r >= 2) s1 += X[i+1];
    if (r >= 3) s2 += X[i+2];

    float m01 = s0 + s1;
    float m23 = s2 + s3;
    float sum = m01 + m23;
    return sum / static_cast<float>(N);
}
double variance_population_serial_4lane(const float* X, int N) {
    if (N <= 1) return 0.0;
    const float mean = mean4(X, N);

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    int i = 0;
    for (; i + 3 < N; i += 4) {
        float d0 = X[i+0] - mean; a0 += d0 * d0;
        float d1 = X[i+1] - mean; a1 += d1 * d1;
        float d2 = X[i+2] - mean; a2 += d2 * d2;
        float d3 = X[i+3] - mean; a3 += d3 * d3;
    }
    int r = N - i;
    if (r >= 1) { float d = X[i+0] - mean; a0 += d*d; }
    if (r >= 2) { float d = X[i+1] - mean; a1 += d*d; }
    if (r >= 3) { float d = X[i+2] - mean; a2 += d*d; }

    float t01 = a0 + a1;
    float t23 = a2 + a3;
    float acc = t01 + t23;

    return static_cast<double>(acc) / static_cast<double>(N);
}
double variance_population_simd_sse(const float* X, int N) {
    if (N <= 1) return 0.0;
    __m128 acc = _mm_setzero_ps();  
    int i = 0;
    for (; i + 3 < N; i += 4) {
        __m128 v = _mm_load_ps(&X[i]);     
        acc = _mm_add_ps(acc, v);          
    }

    __m128 t = _mm_hadd_ps(acc, acc);      // [s0+s1, s2+s3, s0+s1, s2+s3]
    t = _mm_hadd_ps(t, t);                 // [sum, sum, sum, sum]
    float sum = _mm_cvtss_f32(t);

    for (; i < N; ++i) sum += X[i];

    float mean = sum / static_cast<float>(N);
    __m128 mean4 = _mm_set1_ps(mean);      

    __m128 acc2 = _mm_setzero_ps();
    i = 0;
    for (; i + 3 < N; i += 4) {
        __m128 v = _mm_load_ps(&X[i]);      
        __m128 d = _mm_sub_ps(v, mean4);     
        __m128 sq = _mm_mul_ps(d, d);        
        acc2 = _mm_add_ps(acc2, sq);         
    }
    t = _mm_hadd_ps(acc2, acc2);             // [a0+a1, a2+a3, a0+a1, a2+a3]
    t = _mm_hadd_ps(t, t);                   // [acc, acc, acc, acc]
    float acc_val = _mm_cvtss_f32(t);

    for (; i < N; ++i) {
        float d = X[i] - mean;
        acc_val += d * d;
    }

    return static_cast<double>(acc_val) / static_cast<double>(N);
}
int main() {
    const int N = 1000000;
    float* X = (float*)_mm_malloc(sizeof(float) * N, 16);
    srand((unsigned)time(NULL));
    for (int i = 0; i < N; i++) {
        X[i] = (float)rand() / (float)RAND_MAX;
    }

    unsigned long long start1 = rdtsc_now();
    double var_serial = variance_population_serial_4lane(X, N);
    unsigned long long end1 = rdtsc_now();
    unsigned long long t2 = rdtsc_now();
    double var_simd = variance_population_simd_sse(X, N);
    unsigned long long t3 = rdtsc_now();
    _mm_free(X);
    std::cout << std::fixed << std::setprecision(5);
    std::cout << "var serial = " << var_serial << "\n";
    std::cout << "var SIMD   = " << var_simd   << "\n";
    std::cout << "Cpu cycles (SIMD) = " << (t3 - t2) << "\n";
    std::cout << "Cpu cycles (Serial) = " << (end1 - start1) << "\n";
    std::cout << "Speedup = " << (double)(end1 - start1) / (double)(t3 - t2) << "x\n";
    return 0;
}
