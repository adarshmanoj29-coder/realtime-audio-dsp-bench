#ifndef NLMS_AEC_H
#define NLMS_AEC_H

/*
 * NLMS acoustic echo canceller in C, two versions:
 *   - float:        reference implementation (32-bit float)
 *   - fixed-point:  Q15 audio samples, Q30 filter taps, 64-bit accumulators,
 *                   as it would run on a DSP or microcontroller without an FPU
 *
 * Both process one sample at a time (streaming), so they can run in a real-time
 * audio callback. Memory: L taps + 2*L history samples per instance.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT
#endif

#define AEC_MAX_TAPS 4096

/* ---------- float version ---------- */
typedef struct {
    int L;
    float mu;
    float eps;
    float energy;                   /* running sum of x^2 over the last L samples */
    int pos;                        /* write position in the history buffer */
    float w[AEC_MAX_TAPS];          /* filter taps */
    float x[2 * AEC_MAX_TAPS];      /* far-end history, stored twice (no wrap-around) */
} NlmsF32;

EXPORT void nlms_f32_init(NlmsF32 *s, int L, float mu, float eps);
EXPORT float nlms_f32_process(NlmsF32 *s, float far, float mic);   /* returns e(n) */
EXPORT void nlms_f32_process_buffer(NlmsF32 *s, const float *far, const float *mic,
                                    float *out, size_t n);

/* ---------- fixed-point (Q15 / Q30) version ---------- */
typedef struct {
    int L;
    int32_t mu_q15;                 /* step size in Q15 (0.5 -> 16384) */
    int64_t eps_q30;                /* regularisation in Q30 */
    int64_t energy_q30;             /* running sum of x^2 in Q30 */
    int pos;
    int32_t w[AEC_MAX_TAPS];        /* taps in Q30 (range about +-2) */
    int16_t x[2 * AEC_MAX_TAPS];    /* far-end history in Q15 */
} NlmsQ15;

EXPORT void nlms_q15_init(NlmsQ15 *s, int L, int32_t mu_q15, int64_t eps_q30);
EXPORT int16_t nlms_q15_process(NlmsQ15 *s, int16_t far, int16_t mic);
EXPORT void nlms_q15_process_buffer(NlmsQ15 *s, const int16_t *far, const int16_t *mic,
                                    int16_t *out, size_t n);

#endif
