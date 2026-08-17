#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <chrono>
#include <cstdint>
#include <x86intrin.h>
#include <cmath>
#include <immintrin.h>


using namespace std;
using namespace cv;
using namespace std::chrono;

static const string INPUT_PATH  = "assets/base.jpg";
static const string OUT_GRAY    = "output/gray.png";
static const string OUT_SOBELX  = "output/sobel-x-serial.png";
static const string OUT_SOBELY  = "output/sobel-y-serial.png";
static const string OUT_MAG = "output/edge-serial-sse-pipeline.png";
static const string OUT_SOBELX_SSE = "output/sobel-x-simd.png";
static const string OUT_SOBELY_SSE = "output/sobel-y-simd.png";
static const string OUT_MAG_SSE = "output/edge-simd-sse-pipeline.png";



struct CycleTimer {
    using clock = high_resolution_clock;
    clock::time_point t0;
    unsigned long long c0 = 0, c1 = 0;

    static inline void cpuid_barrier() {
#if defined(_MSC_VER)
        int info[4];
        __cpuid(info, 0);
#elif defined(__GNUC__) || defined(__clang__)
        unsigned int a, b, c, d;
        __asm__ __volatile__("cpuid"
                             : "=a"(a), "=b"(b), "=c"(c), "=d"(d)
                             : "a"(0));
#endif
    }
    static inline unsigned long long rdtsc_now() {
#if defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__)
        return __rdtsc();
#else
        return 0ULL;
#endif
    }

    void start() {
        cpuid_barrier();           // serialize
        c0 = rdtsc_now();          // read cycles
        t0 = clock::now();         // optional ms
    }
    pair<double, unsigned long long> stop() {
        cpuid_barrier();
        c1 = rdtsc_now();
        auto t1 = clock::now();
        double ms = duration<double, milli>(t1 - t0).count();
        return {ms, c1 - c0};
    }
};

static inline int clampi(int v, int hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

Mat load_image(const string& path) {
    Mat img = imread(path, IMREAD_COLOR);
    if (img.empty()) {
        cerr << "Cannot read image: " << path << "\n";
        exit(1);
    }
    return img;
}

Mat to_gray(const Mat& bgr) {
    CV_Assert(bgr.type() == CV_8UC3);
    Mat gray;
    cvtColor(bgr, gray, COLOR_BGR2GRAY);
    return gray;
}

void gaussian3x3_serial(const Mat& gray, Mat& blurred) {
    CV_Assert(gray.type() == CV_8UC1);
    const int rows = gray.rows, cols = gray.cols;
    blurred.create(rows, cols, CV_8UC1);

    for (int y = 0; y < rows; ++y) {
        int ym1 = clampi(y - 1, rows - 1);
        int yp1 = clampi(y + 1, rows - 1);
        const uchar* r0 = gray.ptr<uchar>(ym1);
        const uchar* r1 = gray.ptr<uchar>(y);
        const uchar* r2 = gray.ptr<uchar>(yp1);
        uchar* out = blurred.ptr<uchar>(y);

        for (int x = 0; x < cols; ++x) {
            int xm1 = clampi(x - 1, cols - 1);
            int xp1 = clampi(x + 1, cols - 1);

            int p00 = r0[xm1], p01 = r0[x],   p02 = r0[xp1];
            int p10 = r1[xm1], p11 = r1[x],   p12 = r1[xp1];
            int p20 = r2[xm1], p21 = r2[x],   p22 = r2[xp1];

            int sum =
                1*p00 + 2*p01 + 1*p02 +
                2*p10 + 4*p11 + 2*p12 +
                1*p20 + 2*p21 + 1*p22;

            out[x] = (uchar)((sum + 8) >> 4); 
        }
    }
}
void sobel3x3_serial(const Mat& src8u, Mat& gx16s, Mat& gy16s) {
    CV_Assert(src8u.type()==CV_8UC1);
    const int rows = src8u.rows, cols = src8u.cols;
    gx16s.create(rows, cols, CV_16S);
    gy16s.create(rows, cols, CV_16S);

    for (int y=0; y<rows; ++y) {
        int ym1 = clampi(y-1, rows-1), yp1 = clampi(y+1, rows-1);
        const uchar* r0 = src8u.ptr<uchar>(ym1);
        const uchar* r1 = src8u.ptr<uchar>(y);
        const uchar* r2 = src8u.ptr<uchar>(yp1);

        short* gx = gx16s.ptr<short>(y);
        short* gy = gy16s.ptr<short>(y);

        for (int x=0; x<cols; ++x) {
            int xm1 = clampi(x-1, cols-1), xp1 = clampi(x+1, cols-1);

            int p00=r0[xm1], p01=r0[x],   p02=r0[xp1];
            int p10=r1[xm1], p11=r1[x],   p12=r1[xp1];
            int p20=r2[xm1], p21=r2[x],   p22=r2[xp1];

            int gx_sum = (-1*p00) + ( 0*p01) + ( 1*p02)
                       + (-2*p10) + ( 0*p11) + ( 2*p12)
                       + (-1*p20) + ( 0*p21) + ( 1*p22);

            int gy_sum = (-1*p00) + (-2*p01) + (-1*p02)
                       + ( 0*p10) + ( 0*p11) + ( 0*p12)
                       + ( 1*p20) + ( 2*p21) + ( 1*p22);

            gx[x] = (short)gx_sum;
            gy[x] = (short)gy_sum;
        }
    }
}

void magnitude_serial(const Mat& gx16s, const Mat& gy16s, Mat& mag8u) {
    CV_Assert(gx16s.type() == CV_16S && gy16s.type() == CV_16S);
    CV_Assert(gx16s.size() == gy16s.size());

    const int rows = gx16s.rows, cols = gx16s.cols;
    mag8u.create(rows, cols, CV_8UC1);

    for (int y = 0; y < rows; ++y) {
        const short* gx = gx16s.ptr<short>(y);
        const short* gy = gy16s.ptr<short>(y);
        uchar* out = mag8u.ptr<uchar>(y);

        for (int x = 0; x < cols; ++x) {
            int sx = gx[x];
            int sy = gy[x];
            double v = std::sqrt( double(sx)*sx + double(sy)*sy );
            int iv = (int)(v + 0.5);       
            if (iv > 255) iv = 255;    
            out[x] = (uchar)iv;
        }
    }
}


//--------parallel------
static void gaussian_horiz_sse_u8_to_u16(const cv::Mat& src8u, cv::Mat& tmp16u) {
    CV_Assert(src8u.type() == CV_8UC1);
    const int rows = src8u.rows, cols = src8u.cols;
    tmp16u.create(rows, cols, CV_16UC1);

    for (int y = 0; y < rows; ++y) {
        const uint8_t* s = src8u.ptr<uint8_t>(y);
        uint16_t* d = tmp16u.ptr<uint16_t>(y);

        {
            int p0 = s[0], p1 = s[0], p2 = s[1];
            d[0] = (uint16_t)(p0 + (p1 << 1) + p2); 
        }

        int x = 1;
        for (; x + 15 <= cols - 2; x += 16) {
            __m128i vL = _mm_loadu_si128((const __m128i*)(s + x - 1));
            __m128i vC = _mm_loadu_si128((const __m128i*)(s + x));
            __m128i vR = _mm_loadu_si128((const __m128i*)(s + x + 1));

            __m128i Llo = _mm_unpacklo_epi8(vL, _mm_setzero_si128());
            __m128i Lhi = _mm_unpackhi_epi8(vL, _mm_setzero_si128());
            __m128i Clo = _mm_unpacklo_epi8(vC, _mm_setzero_si128());
            __m128i Chi = _mm_unpackhi_epi8(vC, _mm_setzero_si128());
            __m128i Rlo = _mm_unpacklo_epi8(vR, _mm_setzero_si128());
            __m128i Rhi = _mm_unpackhi_epi8(vR, _mm_setzero_si128());

            __m128i twoC_lo = _mm_slli_epi16(Clo, 1);
            __m128i twoC_hi = _mm_slli_epi16(Chi, 1);

            __m128i Slo = _mm_add_epi16(_mm_add_epi16(Llo, twoC_lo), Rlo);
            __m128i Shi = _mm_add_epi16(_mm_add_epi16(Lhi, twoC_hi), Rhi);

            _mm_storeu_si128((__m128i*)(d + x),     Slo);
            _mm_storeu_si128((__m128i*)(d + x + 8), Shi);
        }

        for (; x <= cols - 2; ++x) {
            int p0 = s[x - 1], p1 = s[x], p2 = s[x + 1];
            d[x] = (uint16_t)(p0 + (p1 << 1) + p2);
        }

        {
            int xr = cols - 1;
            int p0 = s[xr - 1], p1 = s[xr], p2 = s[xr];
            d[xr] = (uint16_t)(p0 + (p1 << 1) + p2);
        }
    }
}

static void gaussian_vert_sse_u16_to_u8(const cv::Mat& tmp16u, cv::Mat& dst8u) {
    CV_Assert(tmp16u.type() == CV_16UC1);
    const int rows = tmp16u.rows, cols = tmp16u.cols;
    dst8u.create(rows, cols, CV_8UC1);

    for (int y = 0; y < rows; ++y) {
        int ym1 = (y == 0) ? 0 : (y - 1);
        int yp1 = (y == rows - 1) ? (rows - 1) : (y + 1);

        const uint16_t* r0 = tmp16u.ptr<uint16_t>(ym1);
        const uint16_t* r1 = tmp16u.ptr<uint16_t>(y);
        const uint16_t* r2 = tmp16u.ptr<uint16_t>(yp1);
        uint8_t* out = dst8u.ptr<uint8_t>(y);

        int x = 0;
        for (; x + 15 < cols; x += 16) {
            __m128i a0 = _mm_loadu_si128((const __m128i*)(r0 + x));
            __m128i a1 = _mm_loadu_si128((const __m128i*)(r1 + x));
            __m128i a2 = _mm_loadu_si128((const __m128i*)(r2 + x));

            __m128i two_a1 = _mm_slli_epi16(a1, 1);
            __m128i S = _mm_add_epi16(_mm_add_epi16(a0, two_a1), a2); 

            __m128i S_round = _mm_add_epi16(S, _mm_set1_epi16(8));
            __m128i S_div16 = _mm_srli_epi16(S_round, 4);

            __m128i lo = S_div16;
            __m128i hi = _mm_loadu_si128((const __m128i*)(r0 + x));
            __m128i S2 = _mm_loadu_si128((const __m128i*)(r0 + x)); 
            (void)hi; (void)S2; 
            __m128i S_lo = S_div16; 
            __m128i S_hi = _mm_loadu_si128((const __m128i*)(r0 + x)); 
            alignas(16) uint16_t buf16[16];
            _mm_store_si128((__m128i*)buf16, S_div16);
            for (int i = 0; i < 16; ++i) out[x + i] = (uint8_t)buf16[i];
        }
        for (; x < cols; ++x) {
            int sum = r0[x] + (r1[x] << 1) + r2[x];
            int v = (sum + 8) >> 4;
            out[x] = (uint8_t)v;
        }
    }
}

void gaussian3x3_sse(const cv::Mat& gray8u, cv::Mat& blurred8u) {
    CV_Assert(gray8u.type() == CV_8UC1);
    cv::Mat tmp16u;
    gaussian_horiz_sse_u8_to_u16(gray8u, tmp16u);
    gaussian_vert_sse_u16_to_u8(tmp16u, blurred8u);
}
static inline void row_hdiff_u8_to_s16_sse(const uint8_t* s, int cols, int16_t* d) {
    d[0] = (int16_t)((int)s[1] - (int)s[0]);

    int x = 1;
    for (; x + 15 <= cols - 2; x += 16) {
        __m128i vL = _mm_loadu_si128((const __m128i*)(s + x - 1));
        __m128i vR = _mm_loadu_si128((const __m128i*)(s + x + 1));

        __m128i Llo = _mm_unpacklo_epi8(vL, _mm_setzero_si128());
        __m128i Lhi = _mm_unpackhi_epi8(vL, _mm_setzero_si128());
        __m128i Rlo = _mm_unpacklo_epi8(vR, _mm_setzero_si128());
        __m128i Rhi = _mm_unpackhi_epi8(vR, _mm_setzero_si128());

        __m128i Dlo = _mm_sub_epi16(Rlo, Llo);
        __m128i Dhi = _mm_sub_epi16(Rhi, Lhi);

        _mm_storeu_si128((__m128i*)(d + x),     Dlo);
        _mm_storeu_si128((__m128i*)(d + x + 8), Dhi);
    }
    for (; x <= cols - 2; ++x) {
        d[x] = (int16_t)((int)s[x + 1] - (int)s[x - 1]);
    }
    d[cols - 1] = (int16_t)((int)s[cols - 1] - (int)s[cols - 2]);
}

static inline void row_vdiff_u8_to_s16_sse(const uint8_t* top,
                                           const uint8_t* bot,
                                           int cols,
                                           int16_t* d) {
    int x = 0;
    for (; x + 15 < cols; x += 16) {
        __m128i vT = _mm_loadu_si128((const __m128i*)(top + x));
        __m128i vB = _mm_loadu_si128((const __m128i*)(bot + x));

        __m128i Tlo = _mm_unpacklo_epi8(vT, _mm_setzero_si128());
        __m128i Thi = _mm_unpackhi_epi8(vT, _mm_setzero_si128());
        __m128i Blo = _mm_unpacklo_epi8(vB, _mm_setzero_si128());
        __m128i Bhi = _mm_unpackhi_epi8(vB, _mm_setzero_si128());

        __m128i Dlo = _mm_sub_epi16(Blo, Tlo);
        __m128i Dhi = _mm_sub_epi16(Bhi, Thi);

        _mm_storeu_si128((__m128i*)(d + x),     Dlo);
        _mm_storeu_si128((__m128i*)(d + x + 8), Dhi);
    }
    for (; x < cols; ++x) d[x] = (int16_t)((int)bot[x] - (int)top[x]);
}

static inline void row_hsmooth_s16_sse(const int16_t* s, int cols, int16_t* d) {
    d[0] = (int16_t)(s[0] + (s[0] << 1) + s[1]); 

    int x = 1;
    for (; x + 7 <= cols - 2; x += 8) { 
        __m128i L = _mm_loadu_si128((const __m128i*)(s + x - 1));
        __m128i C = _mm_loadu_si128((const __m128i*)(s + x));
        __m128i R = _mm_loadu_si128((const __m128i*)(s + x + 1));

        __m128i twoC = _mm_slli_epi16(C, 1);
        __m128i S = _mm_add_epi16(_mm_add_epi16(L, twoC), R);
        _mm_storeu_si128((__m128i*)(d + x), S);
    }
    for (; x <= cols - 2; ++x) d[x] = (int16_t)(s[x - 1] + (s[x] << 1) + s[x + 1]);

    d[cols - 1] = (int16_t)(s[cols - 2] + (s[cols - 1] << 1) + s[cols - 1]); 
}

static inline void row_vsmooth_s16_sse(const int16_t* top,
                                       const int16_t* mid,
                                       const int16_t* bot,
                                       int cols,
                                       int16_t* d) {
    int x = 0;
    for (; x + 7 < cols; x += 8) {
        __m128i T = _mm_loadu_si128((const __m128i*)(top + x));
        __m128i M = _mm_loadu_si128((const __m128i*)(mid + x));
        __m128i B = _mm_loadu_si128((const __m128i*)(bot + x));

        __m128i twoM = _mm_slli_epi16(M, 1);
        __m128i S = _mm_add_epi16(_mm_add_epi16(T, twoM), B);
        _mm_storeu_si128((__m128i*)(d + x), S);
    }
    for (; x < cols; ++x) d[x] = (int16_t)(top[x] + (mid[x] << 1) + bot[x]);
}
void sobel_gx_sse(const cv::Mat& src8u, cv::Mat& gx16s) {
    CV_Assert(src8u.type() == CV_8UC1);
    const int rows = src8u.rows, cols = src8u.cols;
    cv::Mat tmp(rows, cols, CV_16SC1);

    for (int y = 0; y < rows; ++y) {
        const uint8_t* s = src8u.ptr<uint8_t>(y);
        int16_t* t = tmp.ptr<int16_t>(y);
        row_hdiff_u8_to_s16_sse(s, cols, t);
    }

    gx16s.create(rows, cols, CV_16SC1);
    for (int y = 0; y < rows; ++y) {
        int ym1 = (y == 0) ? 0 : (y - 1);
        int yp1 = (y == rows - 1) ? (rows - 1) : (y + 1);
        const int16_t* r0 = tmp.ptr<int16_t>(ym1);
        const int16_t* r1 = tmp.ptr<int16_t>(y);
        const int16_t* r2 = tmp.ptr<int16_t>(yp1);
        int16_t* out = gx16s.ptr<int16_t>(y);
        row_vsmooth_s16_sse(r0, r1, r2, cols, out);
    }
}

void sobel_gy_sse(const cv::Mat& src8u, cv::Mat& gy16s) {
    CV_Assert(src8u.type() == CV_8UC1);
    const int rows = src8u.rows, cols = src8u.cols;
    cv::Mat tmp(rows, cols, CV_16SC1);

    for (int y = 0; y < rows; ++y) {
        int ym1 = (y == 0) ? 0 : (y - 1);
        int yp1 = (y == rows - 1) ? (rows - 1) : (y + 1);
        const uint8_t* top = src8u.ptr<uint8_t>(ym1);
        const uint8_t* bot = src8u.ptr<uint8_t>(yp1);
        int16_t* t = tmp.ptr<int16_t>(y);
        row_vdiff_u8_to_s16_sse(top, bot, cols, t);
    }

    gy16s.create(rows, cols, CV_16SC1);
    for (int y = 0; y < rows; ++y) {
        const int16_t* s = tmp.ptr<int16_t>(y);
        int16_t* out = gy16s.ptr<int16_t>(y);
        row_hsmooth_s16_sse(s, cols, out);
    }
}
static inline __m128i sign_extend_16_to_32_low(__m128i v16) {
    __m128i negmask = _mm_cmpgt_epi16(_mm_setzero_si128(), v16); 
    return _mm_unpacklo_epi16(v16, negmask); 
}
static inline __m128i sign_extend_16_to_32_high(__m128i v16) {
    __m128i negmask = _mm_cmpgt_epi16(_mm_setzero_si128(), v16);
    return _mm_unpackhi_epi16(v16, negmask); 
}

void magnitude_sse(const cv::Mat& gx16s, const cv::Mat& gy16s, cv::Mat& mag8u) {
    CV_Assert(gx16s.type() == CV_16S && gy16s.type() == CV_16S);
    CV_Assert(gx16s.size() == gy16s.size());

    const int rows = gx16s.rows, cols = gx16s.cols;
    mag8u.create(rows, cols, CV_8UC1);

    for (int y = 0; y < rows; ++y) {
        const int16_t* gx = gx16s.ptr<int16_t>(y);
        const int16_t* gy = gy16s.ptr<int16_t>(y);
        uint8_t* out = mag8u.ptr<uint8_t>(y);

        int x = 0;
        for (; x + 7 < cols; x += 8) {
            __m128i vx = _mm_loadu_si128((const __m128i*)(gx + x));
            __m128i vy = _mm_loadu_si128((const __m128i*)(gy + x));

            __m128i vx_lo32 = sign_extend_16_to_32_low(vx);
            __m128i vx_hi32 = sign_extend_16_to_32_high(vx);
            __m128i vy_lo32 = sign_extend_16_to_32_low(vy);
            __m128i vy_hi32 = sign_extend_16_to_32_high(vy);

            // int32 → float
            __m128 fx_lo = _mm_cvtepi32_ps(vx_lo32);
            __m128 fx_hi = _mm_cvtepi32_ps(vx_hi32);
            __m128 fy_lo = _mm_cvtepi32_ps(vy_lo32);
            __m128 fy_hi = _mm_cvtepi32_ps(vy_hi32);

            // sqr & sum
            __m128 sum_lo = _mm_add_ps(_mm_mul_ps(fx_lo, fx_lo), _mm_mul_ps(fy_lo, fy_lo));
            __m128 sum_hi = _mm_add_ps(_mm_mul_ps(fx_hi, fx_hi), _mm_mul_ps(fy_hi, fy_hi));

            // sqrt
            __m128 mag_lo = _mm_sqrt_ps(sum_lo);
            __m128 mag_hi = _mm_sqrt_ps(sum_hi);

            __m128i i_lo = _mm_cvtps_epi32(mag_lo);
            __m128i i_hi = _mm_cvtps_epi32(mag_hi);

            __m128i packed16 = _mm_packs_epi32(i_lo, i_hi);

            __m128i packed8 = _mm_packus_epi16(packed16, _mm_setzero_si128());

            _mm_storel_epi64((__m128i*)(out + x), packed8);
        }
        for (; x < cols; ++x) {
            int sx = gx[x], sy = gy[x];
            double v = std::sqrt(double(sx)*sx + double(sy)*sy);
            int iv = (int)(v + 0.5);
            out[x] = (uint8_t)(iv > 255 ? 255 : iv);
        }
    }
}
void save_image(const string& path, const Mat& img) {
    if (!imwrite(path, img)) {
        cerr << "Cannot write image: " << path << "\n";
        exit(2);
    }
}
// ---------------- main ----------------
int main(int argc, char** argv) {
    string in_path = (argc >= 2) ? argv[1] : INPUT_PATH;

    cout << "Loading: " << in_path << "\n";
    Mat bgr = load_image(in_path);
    cout << "Image size: " << bgr.cols << "x" << bgr.rows << "\n";

    for (int i = 0; i < 2; ++i) {
        Mat g, bl;
        g = to_gray(bgr);
        gaussian3x3_serial(g, bl);
    }

    CycleTimer tg; tg.start();
    Mat gray = to_gray(bgr);
    auto [ms_gray, cyc_gray] = tg.stop();


    CycleTimer tb; tb.start();
    Mat blurred;
    gaussian3x3_serial(gray, blurred);
    auto [ms_blur, cyc_blur] = tb.stop();


    CycleTimer ts; ts.start();
    Mat gx16s, gy16s;
    sobel3x3_serial(blurred, gx16s, gy16s);
    auto [ms_sobel, cyc_sobel] = ts.stop();

    Mat gx8u, gy8u;
    convertScaleAbs(gx16s, gx8u); // abs(gx) → 0..255
    convertScaleAbs(gy16s, gy8u);

    CycleTimer tm; tm.start();
    Mat mag8u;
    magnitude_serial(gx16s, gy16s, mag8u);
    auto [ms_mag, cyc_mag] = tm.stop();

//-------parallel-----
    CycleTimer tbs; tbs.start();
    Mat blurred_sse;
    gaussian3x3_sse(gray, blurred_sse);
    auto [ms_blur_sse, cyc_blur_sse] = tbs.stop();

    CycleTimer tsse1; tsse1.start();
    Mat gx16s_sse, gy16s_sse;
    sobel_gx_sse(blurred, gx16s_sse);
    sobel_gy_sse(blurred, gy16s_sse);
    auto [ms_sobel_sse, cyc_sobel_sse] = tsse1.stop();

    CycleTimer tsse; tsse.start();
    Mat gx8u_sse, gy8u_sse;
    convertScaleAbs(gx16s_sse, gx8u_sse);
    convertScaleAbs(gy16s_sse, gy8u_sse);

    CycleTimer tm_sse; tm_sse.start();
    Mat mag8u_sse;
    magnitude_sse(gx16s_sse, gy16s_sse, mag8u_sse);
    auto [ms_mag_sse, cyc_mag_sse] = tm_sse.stop();

//save image
    save_image(OUT_SOBELX_SSE, gx8u_sse);
    save_image(OUT_SOBELY_SSE, gy8u_sse);
    save_image(OUT_MAG_SSE, mag8u_sse);
    save_image(OUT_MAG, mag8u);
    save_image(OUT_GRAY,   gray);
    save_image(OUT_SOBELX, gx8u);
    save_image(OUT_SOBELY, gy8u);

//------speedup------
    unsigned long long serial_kernels_cycles =
    cyc_blur   + cyc_sobel   + cyc_mag    ;
    unsigned long long sse_kernels_cycles =
    cyc_blur_sse  +  cyc_sobel_sse   + cyc_mag_sse ;
    double serial_kernels_ms = ms_blur + ms_sobel + ms_mag;
    double sse_kernels_ms    = ms_blur_sse + ms_sobel_sse + ms_mag_sse;
    double speedup_kernels = (sse_kernels_cycles == 0)
    ? 0.0
    : (double)serial_kernels_cycles / (double)sse_kernels_cycles;


    cout << "Blur3x3 (serial): " << cyc_blur  << " cycles  (" << ms_blur  << " ms)\n";
    cout << "Blur3x3 (SSE):    " << cyc_blur_sse << " cycles  (" << ms_blur_sse << " ms)\n";
    cout << "Sobel X/Y (SSE): " << cyc_sobel_sse << " cycles  ("
        << ms_sobel_sse << " ms)\n";
    cout << "Sobel X/Y (serial):" << cyc_sobel << " cycles  (" << ms_sobel << " ms)\n";
    cout << "Magnitude (SSE): " << cyc_mag_sse << " cycles  (" << ms_mag_sse << " ms)\n";
    cout << "Magnitude(serial):" << cyc_mag    << " cycles  (" << ms_mag   << " ms)\n";
    std::cout << "Serial cycles: " << serial_kernels_cycles
            << "   | SSE cycles: " << sse_kernels_cycles << '\n';
    std::cout << "Speedup (cycles): " << speedup_kernels << "x\n";
    std::cout << "Serial time: " << serial_kernels_ms << " ms"
            << "   | SSE time: " << sse_kernels_ms << " ms\n";
    return 0;
}
