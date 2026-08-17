#include "ipp.h"
#include <stdio.h>
#include <x86intrin.h>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#include "../common/Timer.hpp"

#define N_REPEAT 1000
#define INPUT_IMAGE "./assets/base.jpg"
#define SERIAL_OUTPUT "./output/edge-serial.png"
#define PARALLEL_OUTPUT "./output/edge-simd.png"

void serial_gaussian_blur(const cv::Mat &in_image, cv::Mat &out_image)
{
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;

    int idx, idx_pre, idx_cur, idx_next, temp;
    int cols[3];

    unsigned char *in_img = (unsigned char *)in_image.data;
    unsigned char *out_img = (unsigned char *)out_image.data;
    
    for (int i = 1; i < NROWS-1; i++)
    {
        idx = i * NCOLS + 1;
        
        idx_pre = (idx - 1) % 3;
        idx_cur = idx % 3;
        idx_next = (idx + 1) % 3;

        cols[idx_pre] = (in_img[idx - 1] << 1) + (in_img[idx - 1 - NCOLS] + in_img[idx - 1 + NCOLS]);
        cols[idx_cur] = (in_img[idx] << 1) + (in_img[idx - NCOLS] + in_img[idx + NCOLS]);
        cols[idx_next] = (in_img[idx + 1] << 1) + (in_img[idx + 1 - NCOLS] + in_img[idx + 1 + NCOLS]);

        temp = (cols[idx_cur] << 1) + (cols[idx_pre] + cols[idx_next]);
        out_img[idx++] = temp >> 4;

        for (int j = 2; j < NCOLS - 1; j++)
        {
            idx_pre = (idx - 1) % 3;
            idx_cur = idx % 3;
            idx_next = (idx + 1) % 3;

            temp = (temp + cols[idx_cur]) - (cols[idx_next] + cols[idx_pre]);
            cols[idx_next] = (in_img[idx + 1] << 1) + (in_img[idx + 1 - NCOLS] + in_img[idx + 1 + NCOLS]);
            temp += cols[idx_next];
            out_img[idx++] = temp >> 4;
        }
    }
}

void serial_sobel_x(const cv::Mat &in_image, cv::Mat &out_image)
{
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;

    int idx, idx_pre, idx_cur, idx_next, temp;
    int cols[3];
    
    unsigned char *in_img = (unsigned char *)in_image.data;
    short *out_img = (short *)out_image.data;
    
    for (int i = 1; i < NROWS - 1; i++)
    {
        idx = i * NCOLS + 1;

        idx_pre = (idx - 1) % 3;
        idx_cur = idx % 3;
        idx_next = (idx + 1) % 3;

        cols[idx_pre] = 2 * in_img[idx - 1] + (in_img[idx - 1 - NCOLS] + in_img[idx - 1 + NCOLS]);
        cols[idx_cur] = 2 * in_img[idx] + (in_img[idx - NCOLS] + in_img[idx + NCOLS]);
        cols[idx_next] = 2 * in_img[idx + 1] + (in_img[idx + 1 - NCOLS] + in_img[idx + 1 + NCOLS]);

        temp = cols[idx_next] - cols[idx_pre];
        out_img[idx++] = temp;
        for (int j = 2; j < NCOLS - 1; j++)
        {
            idx_pre = (idx - 1) % 3;
            idx_cur = idx % 3;
            idx_next = (idx + 1) % 3;

            temp = (temp - cols[idx_pre]) - (cols[idx_cur] - cols[idx_next]);
            cols[idx_next] = 2 * in_img[idx + 1] + (in_img[idx + 1 - NCOLS] + in_img[idx + 1 + NCOLS]);
            temp += cols[idx_next];
            out_img[idx++] = temp;
        }
    }
}

void serial_sobel_y(const cv::Mat &in_image, cv::Mat &out_image)
{
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;

    int idx, idx_pre, idx_cur, idx_next, temp;
    int cols[3];

    unsigned char *in_img = (unsigned char *) in_image.data;
    short *out_img = (short *)out_image.data;

    for (int i = 1; i < NROWS - 1; i++)
    {
        idx = i * NCOLS + 1;

        idx_pre = (idx - 1) % 3;
        idx_cur = idx % 3;
        idx_next = (idx + 1) % 3;

        cols[idx_pre] = in_img[idx - 1 + NCOLS] - in_img[idx - 1 - NCOLS];
        cols[idx_cur] = in_img[idx + NCOLS] - in_img[idx - NCOLS];
        cols[idx_next] = in_img[idx + 1 + NCOLS] - in_img[idx + 1 - NCOLS];

        temp = cols[idx_pre] + 2 * cols[idx_cur] + cols[idx_next];
        out_img[idx++] = temp;

        for (int j = 2; j < NCOLS - 1; j++)
        {
            idx_pre = (idx - 1) % 3;
            idx_cur = idx % 3;
            idx_next = (idx + 1) % 3;

            cols[idx_next] = in_img[idx + 1 + NCOLS] - in_img[idx + 1 - NCOLS];
            temp = cols[idx_pre] + 2 * cols[idx_cur] + cols[idx_next];
            out_img[idx++] = temp;
        }
    }
}

void serial(const cv::Mat &in_image, cv::Mat &out_image)
{
    serial_gaussian_blur(in_image, out_image);
    cv::Mat sobel_x, sobel_y;
    sobel_x.create(in_image.size(), CV_16SC1);
    sobel_y.create(in_image.size(), CV_16SC1);
    serial_sobel_x(out_image, sobel_x);
    serial_sobel_y(out_image, sobel_y);
    
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;

    short *sobelx = (short *)sobel_x.data;
    short *sobely = (short *)sobel_y.data;
    unsigned char *out_img = (unsigned char *)out_image.data;

    int idx;
    for (int i = 1; i < NROWS - 1; i++)
        for (int j = 1; j < NCOLS - 1; j++)
        {
            idx = i * NCOLS + j;
            out_img[idx] = std::round(std::min((std::sqrt(sobelx[idx] * sobelx[idx] + sobely[idx] * sobely[idx])), 255.0));
        }
}

void parallel_gaussian_blur(const cv::Mat &in_image, cv::Mat &out_image)
{
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;

    int idx, j;

    unsigned char *in_img = (unsigned char *)in_image.data;
    unsigned char *out_img = (unsigned char *)out_image.data;
    
    __m256i pre, cur, next;
    __m128i img_top, img_mid, img_bot;
    __m256i img_top256, img_mid256, img_bot256;
    __m256i temp, res;

    for (int i = 1; i < NROWS - 1; i++)
    {
        for (j = 1; j < NCOLS - 16; j+=16)
        {
            idx = i * NCOLS + j;

            img_top = _mm_lddqu_si128((__m128i *)(in_img + idx - 1 - NCOLS));
            img_mid = _mm_lddqu_si128((__m128i *)(in_img + idx - 1));
            img_bot = _mm_lddqu_si128((__m128i *)(in_img + idx - 1 + NCOLS));

            img_top256 = _mm256_cvtepu8_epi16(img_top);
            img_mid256 = _mm256_cvtepu8_epi16(img_mid);
            img_bot256 = _mm256_cvtepu8_epi16(img_bot);

            pre = _mm256_add_epi16(_mm256_slli_epi16(img_mid256, 1), _mm256_add_epi16(img_top256, img_bot256));

            img_top = _mm_lddqu_si128((__m128i *)(in_img + idx - NCOLS));
            img_mid = _mm_lddqu_si128((__m128i *)(in_img + idx));
            img_bot = _mm_lddqu_si128((__m128i *)(in_img + idx + NCOLS));

            img_top256 = _mm256_cvtepu8_epi16(img_top);
            img_mid256 = _mm256_cvtepu8_epi16(img_mid);
            img_bot256 = _mm256_cvtepu8_epi16(img_bot);
            cur = _mm256_add_epi16(_mm256_slli_epi16(img_mid256, 1), _mm256_add_epi16(img_top256, img_bot256));

            img_top = _mm_lddqu_si128((__m128i *)(in_img + idx + 1 - NCOLS));
            img_mid = _mm_lddqu_si128((__m128i *)(in_img + idx + 1));
            img_bot = _mm_lddqu_si128((__m128i *)(in_img + idx + 1 + NCOLS));

            img_top256 = _mm256_cvtepu8_epi16(img_top);
            img_mid256 = _mm256_cvtepu8_epi16(img_mid);
            img_bot256 = _mm256_cvtepu8_epi16(img_bot);

            next = _mm256_add_epi16(_mm256_slli_epi16(img_mid256, 1), _mm256_add_epi16(img_top256, img_bot256));

            temp = _mm256_add_epi16(_mm256_slli_epi16(cur, 1), _mm256_add_epi16(pre, next));
            res = _mm256_srli_epi16(temp, 4);
            _mm_storeu_si128((__m128i *)(out_img + idx), _mm_packus_epi16(_mm256_castsi256_si128(res), _mm256_extracti128_si256(res, 1)));
        }
        for (; j < NCOLS - 1; j++)
        {
            idx = i * NCOLS + j;
            int sum = 0;

            sum += in_img[idx - NCOLS - 1];
            sum += 2 * in_img[idx - NCOLS];
            sum += in_img[idx - NCOLS + 1]; 

            sum += 2 * in_img[idx - 1];
            sum += 4 * in_img[idx];
            sum += 2 * in_img[idx + 1];

            sum += in_img[idx + NCOLS - 1];
            sum += 2 * in_img[idx + NCOLS];
            sum += in_img[idx + NCOLS + 1];

            out_img[idx] = sum >> 4;
        }
    }
}

void parallel_sobel_x(const cv::Mat &in_image, cv::Mat &out_image)
{
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;

    int idx, j;

    unsigned char *in_img = (unsigned char *)in_image.data;
    short *out_img = (short *)out_image.data;

    __m256i pre, next;
    __m128i img_top, img_mid, img_bot;
    __m256i img_top256, img_mid256, img_bot256;
    __m256i res;

    for (int i = 1; i < NROWS - 1; i++)
    {
        for (j = 1; j < NCOLS - 16; j += 16)
        {
            idx = i * NCOLS + j;

            img_top = _mm_lddqu_si128((__m128i *)(in_img + idx - 1 - NCOLS));
            img_mid = _mm_lddqu_si128((__m128i *)(in_img + idx - 1));
            img_bot = _mm_lddqu_si128((__m128i *)(in_img + idx - 1 + NCOLS));

            img_top256 = _mm256_cvtepu8_epi16(img_top);
            img_mid256 = _mm256_cvtepu8_epi16(img_mid);
            img_bot256 = _mm256_cvtepu8_epi16(img_bot);

            pre = _mm256_add_epi16(_mm256_slli_epi16(img_mid256, 1), _mm256_add_epi16(img_top256, img_bot256));

            img_top = _mm_lddqu_si128((__m128i *)(in_img + idx + 1 - NCOLS));
            img_mid = _mm_lddqu_si128((__m128i *)(in_img + idx + 1));
            img_bot = _mm_lddqu_si128((__m128i *)(in_img + idx + 1 + NCOLS));

            img_top256 = _mm256_cvtepu8_epi16(img_top);
            img_mid256 = _mm256_cvtepu8_epi16(img_mid);
            img_bot256 = _mm256_cvtepu8_epi16(img_bot);

            next = _mm256_add_epi16(_mm256_slli_epi16(img_mid256, 1), _mm256_add_epi16(img_top256, img_bot256));

            res = _mm256_sub_epi16(next, pre);
            _mm256_storeu_si256((__m256i *)(out_img + idx), res);
        }
        for (; j < NCOLS - 1; j++)
        {
            idx = i * NCOLS + j;
            int sum = 0;

            sum -= in_img[idx - NCOLS - 1];
            sum -= 2 * in_img[idx - 1];
            sum -= in_img[idx + NCOLS - 1];

            sum += in_img[idx - NCOLS + 1];
            sum += 2 * in_img[idx + 1];
            sum += in_img[idx + NCOLS + 1];

            out_img[idx] = sum;
        }
    }
}

void parallel_sobel_y(const cv::Mat &in_image, cv::Mat &out_image)
{
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;

    int idx, j;

    unsigned char *in_img = (unsigned char *)in_image.data;
    short *out_img = (short *)out_image.data;

    __m256i pre, cur, next;
    __m128i img_top, img_bot;
    __m256i img_top256, img_bot256;

    for (int i = 1; i < NROWS - 1; i++)
    {
        for (j = 1; j < NCOLS - 16; j += 16)
        {
            idx = i * NCOLS + j;

            img_top = _mm_lddqu_si128((__m128i *)(in_img + idx - 1 - NCOLS));
            img_bot = _mm_lddqu_si128((__m128i *)(in_img + idx - 1 + NCOLS));

            img_top256 = _mm256_cvtepu8_epi16(img_top);
            img_bot256 = _mm256_cvtepu8_epi16(img_bot);

            pre = _mm256_sub_epi16(img_bot256, img_top256);

            img_top = _mm_lddqu_si128((__m128i *)(in_img + idx - NCOLS));
            img_bot = _mm_lddqu_si128((__m128i *)(in_img + idx + NCOLS));

            img_top256 = _mm256_cvtepu8_epi16(img_top);
            img_bot256 = _mm256_cvtepu8_epi16(img_bot);

            cur = _mm256_sub_epi16(img_bot256, img_top256);

            img_top = _mm_lddqu_si128((__m128i *)(in_img + idx + 1 - NCOLS));
            img_bot = _mm_lddqu_si128((__m128i *)(in_img + idx + 1 + NCOLS));

            img_top256 = _mm256_cvtepu8_epi16(img_top);
            img_bot256 = _mm256_cvtepu8_epi16(img_bot);

            next = _mm256_sub_epi16(img_bot256, img_top256);

            _mm256_storeu_si256((__m256i *)(out_img + idx), _mm256_add_epi16(_mm256_slli_epi16(cur, 1), _mm256_add_epi16(pre, next)));
        }
        for (; j < NCOLS - 1; j++)
        {
            idx = i * NCOLS + j;
            int sum = 0;

            sum -= in_img[idx - NCOLS - 1];
            sum -= 2 * in_img[idx - NCOLS];
            sum -= in_img[idx - NCOLS + 1];

            sum += in_img[idx + NCOLS - 1];
            sum += 2 * in_img[idx + NCOLS];
            sum += in_img[idx + NCOLS + 1];

            out_img[idx] = sum;
        }
    }
}

void parallel(const cv::Mat &in_image, cv::Mat &out_image)
{
    parallel_gaussian_blur(in_image, out_image);
    cv::Mat sobel_x, sobel_y;
    sobel_x.create(in_image.size(), CV_16SC1);
    sobel_y.create(in_image.size(), CV_16SC1);
    parallel_sobel_x(out_image, sobel_x);
    parallel_sobel_y(out_image, sobel_y);

    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;

    short *sobelx = (short *)sobel_x.data;
    short *sobely = (short *)sobel_y.data;
    unsigned char *out_img = (unsigned char *)out_image.data;

    int idx;
    const int stride = 16;
    __m128i order = _mm_setr_epi8(
        0, 1, 2, 3, 8, 9, 10, 11,
        4, 5, 6, 7, 12, 13, 14, 15);

    __m256i sx, sy, i_lo, i_hi, res16;
    __m128i res8;
    __m256 fx_lo, fx_hi, fy_lo, fy_hi, mag_lo, mag_hi;

    for (int i = 1; i < NROWS - 1; i++)
    {
        int j = 1;
        for (; j <= NCOLS - stride; j += stride)
        {
            idx = i * NCOLS + j;

            sx = _mm256_loadu_si256((__m256i const *)(sobelx + idx));
            sy = _mm256_loadu_si256((__m256i const *)(sobely + idx));

            fx_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sx)));
            fx_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sx, 1)));
            fy_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sy)));
            fy_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sy, 1)));

            mag_lo = _mm256_sqrt_ps(_mm256_fmadd_ps(fx_lo, fx_lo,
                                                    _mm256_mul_ps(fy_lo, fy_lo)));
            mag_hi = _mm256_sqrt_ps(_mm256_fmadd_ps(fx_hi, fx_hi,
                                                    _mm256_mul_ps(fy_hi, fy_hi)));

            i_lo = _mm256_cvtps_epi32(mag_lo);
            i_hi = _mm256_cvtps_epi32(mag_hi);

            res16 = _mm256_packus_epi32(i_lo, i_hi);
            res8 = _mm_packus_epi16(_mm256_castsi256_si128(res16),
                                    _mm256_extracti128_si256(res16, 1));

            _mm_storeu_si128((__m128i *)(out_img + idx), _mm_shuffle_epi8(res8, order));
        }

        for (; j < NCOLS - 1; j++)
        {
            int idx = i * NCOLS + j;
            out_img[idx] = std::round(std::min(std::sqrt(sobelx[idx] * sobelx[idx] + sobely[idx] * sobely[idx]), 255.0));
        }
    }
}

int main()
{
    Timer timer;
    cv::Mat in_img = cv::imread(INPUT_IMAGE, cv::IMREAD_GRAYSCALE);
    cv::Mat out_img_ser(in_img.rows, in_img.cols, in_img.type());
    cv::Mat out_img_par(in_img.rows, in_img.cols, in_img.type());

    for (size_t i = 0; i < N_REPEAT / 2; i++)
    {
        timer.startTime();
        parallel(in_img, out_img_par);
        timer.endParallel();

        timer.startTime();
        serial(in_img, out_img_ser);
        timer.endSerial();
    }

    for (size_t i = 0; i < N_REPEAT / 2; i++)
    {
        timer.startTime();
        serial(in_img, out_img_ser);
        timer.endSerial();

        timer.startTime();
        parallel(in_img, out_img_par);
        timer.endParallel();
    }
    timer.report();

    cv::Mat diff_mask;
    cv::compare(out_img_ser, out_img_par, diff_mask, cv::CMP_NE);
    
    int total_non_zero = 0;
    total_non_zero += cv::countNonZero(diff_mask);
    printf("Number of mismatch: %d\n", total_non_zero);

    cv::Mat show_in_img(in_img.rows / 2, in_img.cols / 2, CV_8U);
    cv::resize(in_img, show_in_img, cv::Size(), 0.5, 0.5);
    cv::namedWindow("input", cv::WINDOW_AUTOSIZE);
    cv::imshow("input", show_in_img);

    cv::Mat show_out_img_ser(out_img_ser.rows / 2, out_img_ser.cols / 2, CV_8U);
    cv::resize(out_img_ser, show_out_img_ser, cv::Size(), 0.5, 0.5);
    cv::namedWindow("output(serial)", cv::WINDOW_AUTOSIZE);
    cv::imshow("output(serial)", show_out_img_ser);
    cv::imwrite(SERIAL_OUTPUT, out_img_ser);

    cv::Mat show_out_img_par(out_img_par.rows / 2, out_img_par.cols / 2, CV_8U);
    cv::resize(out_img_par, show_out_img_par, cv::Size(), 0.5, 0.5);
    cv::namedWindow("output(paralal)", cv::WINDOW_AUTOSIZE);
    cv::imshow("output(paralal)", show_out_img_par);
    cv::imwrite(PARALLEL_OUTPUT, out_img_par);
    cv::waitKey(0);
    return 0;
}
