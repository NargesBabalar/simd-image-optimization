#include "ipp.h"
#include <stdio.h>
#include <x86intrin.h>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#include "../common/Timer.hpp"

#define N_REPEAT 1000
#define INPUT_IMAGE "./assets/base.jpg"
#define WATERMARK_IMAGE "./assets/watermark.png"
#define SERIAL_OUTPUT "./output/watermark-serial.png"
#define PARALLEL_OUTPUT "./output/watermark-simd.png"

void serial(const cv::Mat &in_image, const cv::Mat &wm_image, cv::Mat &out_image)
{
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;
    int NCHANNELS = in_image.channels();

    int idx = 0, alpha_idx = 0, wm_value = 0;
    float alpha = 0.0f;

    unsigned char *in_img = (unsigned char *)in_image.data;
    unsigned char *wm_img = (unsigned char *)wm_image.data;
    unsigned char *out_img = (unsigned char *)out_image.data;

    for (int row = 0; row < NROWS; row++)
        for (int col = 0; col < NCOLS; col++) {
            alpha_idx = row * NCOLS * (NCHANNELS + 1) + col * (NCHANNELS + 1) + NCHANNELS;
            alpha = *(wm_img + alpha_idx) ? ((float)(row + col) / (float)(NROWS + NCOLS)) : 0.0f;
            for (int chnl = 0; chnl < NCHANNELS; chnl++)
            {
                idx = row * NCOLS * NCHANNELS + col * NCHANNELS + chnl;
                wm_value = *(wm_img + idx + row * NCOLS + col);
                *(out_img + idx) = (int)(alpha * (wm_value - (*(in_img + idx)))) + (*(in_img + idx));
            }
        }
}

void parallel(const cv::Mat &in_image, const cv::Mat &wm_image, cv::Mat &out_image)
{
    int NROWS = in_image.rows;
    int NCOLS = in_image.cols;
    int NCHANNELS = in_image.channels();
    int idx = 0, alpha_idx = 0;

    __m256i alpha_mask, wm_value, masked_wm, in_value, masked_in;
    __m256i mask_16bit = _mm256_set1_epi32(0x000000FF);

    const __m256i permute_mask = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    __m256 alpha;
    __m256i const0 = _mm256_setzero_si256();
    __m256 const1 = _mm256_set1_ps(1);
    __m256 const8 = _mm256_set1_ps(8);
    __m256 const32 = _mm256_set1_ps(32);
    __m256 width_height = _mm256_set1_ps((float)(NROWS + NCOLS));

    __m256 sequential_vector = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
    __m256 row_col_ref;
    __m256 row_col;

    std::vector<cv::Mat> in_img;
    cv::split(in_image, in_img);
    std::vector<cv::Mat> wm_img;
    cv::split(wm_image, wm_img);
    std::vector<cv::Mat> out_img;
    cv::split(out_image, out_img);

    __m128i a_lo128, b_lo128, a_hi128, b_hi128;
    __m256i a, b, diff_lo, diffi;
    __m256i res1, res2, res3, res4;
    __m256 diffps;

    for (int row = 0; row < NROWS; row++)
    {
        row_col_ref = sequential_vector;
        for (int col = 0; col < NCOLS; col += 32)
        {
            idx = row * NCOLS + col;
            alpha_idx = row * NCOLS + col;
            alpha_mask = _mm256_lddqu_si256((__m256i *)(wm_img[NCHANNELS].data + alpha_idx));
            alpha_mask = _mm256_cmpeq_epi8(alpha_mask, const0);
            for (int chnl = 0; chnl < NCHANNELS; chnl++)
            {
                row_col = row_col_ref;

                wm_value = _mm256_lddqu_si256((__m256i *)(wm_img[chnl].data + idx));
                in_value = _mm256_lddqu_si256((__m256i *)(in_img[chnl].data + idx));

                masked_wm = _mm256_or_si256(wm_value, alpha_mask);
                masked_in = _mm256_or_si256(in_value, alpha_mask);

                a_lo128 = _mm256_extracti128_si256(masked_wm, 0);
                b_lo128 = _mm256_extracti128_si256(masked_in, 0);

                a_hi128 = _mm256_extracti128_si256(masked_wm, 1);
                b_hi128 = _mm256_extracti128_si256(masked_in, 1);

                a = _mm256_cvtepu8_epi32(a_lo128);
                b = _mm256_cvtepu8_epi32(b_lo128);
                diffi = _mm256_sub_epi32(a, b);
                diffps = _mm256_cvtepi32_ps(diffi);

                alpha = _mm256_div_ps(row_col, width_height);
                diffps = _mm256_mul_ps(diffps, alpha);

                res1 = _mm256_cvttps_epi32(diffps);
                res1 = _mm256_and_si256(res1, mask_16bit);

                a = _mm256_cvtepu8_epi32(_mm_srli_si128(a_lo128, 8));
                b = _mm256_cvtepu8_epi32(_mm_srli_si128(b_lo128, 8));
                diffi = _mm256_sub_epi32(a, b);
                diffps = _mm256_cvtepi32_ps(diffi);

                row_col = _mm256_add_ps(row_col, const8);
                alpha = _mm256_div_ps(row_col, width_height);
                diffps = _mm256_mul_ps(diffps, alpha);

                res2 = _mm256_cvttps_epi32(diffps);
                res2 = _mm256_and_si256(res2, mask_16bit);

                a = _mm256_cvtepu8_epi32(a_hi128);
                b = _mm256_cvtepu8_epi32(b_hi128);
                diffi = _mm256_sub_epi32(a, b);
                diffps = _mm256_cvtepi32_ps(diffi);

                row_col = _mm256_add_ps(row_col, const8);
                alpha = _mm256_div_ps(row_col, width_height);
                diffps = _mm256_mul_ps(diffps, alpha);

                res3 = _mm256_cvttps_epi32(diffps);
                res3 = _mm256_and_si256(res3, mask_16bit);

                a = _mm256_cvtepu8_epi32(_mm_srli_si128(a_hi128, 8));
                b = _mm256_cvtepu8_epi32(_mm_srli_si128(b_hi128, 8));
                diffi = _mm256_sub_epi32(a, b);
                diffps = _mm256_cvtepi32_ps(diffi);

                row_col = _mm256_add_ps(row_col, const8);
                alpha = _mm256_div_ps(row_col, width_height);
                diffps = _mm256_mul_ps(diffps, alpha);

                res4 = _mm256_cvttps_epi32(diffps);
                res4 = _mm256_and_si256(res4, mask_16bit);

                res1 = _mm256_packus_epi32(res1, res2);
                res2 = _mm256_packus_epi32(res3, res4);
                res1 = _mm256_packus_epi16(res1, res2);
                res1 = _mm256_permutevar8x32_epi32(res1, permute_mask);
                res1 = _mm256_add_epi8(res1, in_value);
                _mm256_storeu_si256((__m256i *)(out_img[chnl].data + idx), res1);
            }
            row_col_ref = _mm256_add_ps(row_col_ref, const32);
        }
        sequential_vector = _mm256_add_ps(sequential_vector, const1);
    }
    cv::merge(out_img, out_image);
}

int main()
{
    Timer timer;

    cv::Mat in_img = cv::imread(INPUT_IMAGE, cv::IMREAD_UNCHANGED);
    cv::Mat watermark_img = cv::imread(WATERMARK_IMAGE, cv::IMREAD_UNCHANGED);
    cv::Mat out_img_ser(in_img.rows, in_img.cols, in_img.type());
    cv::Mat out_img_par(in_img.rows, in_img.cols, in_img.type());

    cv::Mat wm_img;
    cv::Size target_size = in_img.size();
    cv::resize(watermark_img, wm_img, target_size);

    for (size_t i = 0; i < N_REPEAT / 2; i++)
    {
        timer.startTime();
        parallel(in_img, wm_img, out_img_par);
        timer.endParallel();

        timer.startTime();
        serial(in_img, wm_img, out_img_ser);
        timer.endSerial();
    }

    for (size_t i = 0; i < N_REPEAT / 2; i++)
    {
        timer.startTime();
        serial(in_img, wm_img, out_img_ser);
        timer.endSerial();

        timer.startTime();
        parallel(in_img, wm_img, out_img_par);
        timer.endParallel();
    }
    timer.report();

    cv::Mat diff_mask;
    cv::compare(out_img_ser, out_img_par, diff_mask, cv::CMP_NE);
    
    std::vector<cv::Mat> channels;
    cv::split(diff_mask, channels);
    
    int total_non_zero = 0;
    for (const auto &chnl : channels)
    total_non_zero += cv::countNonZero(chnl);
    printf("\nNumber of mismatch: %d\n", total_non_zero);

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
