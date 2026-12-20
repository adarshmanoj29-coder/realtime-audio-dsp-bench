#include "nlms_aec.h"
#include <string.h>

/* ================= float version ================= */

void nlms_f32_init(NlmsF32 *s, int L, float mu, float eps) {
    memset(s, 0, sizeof(*s));
    s->L = (L > AEC_MAX_TAPS) ? AEC_MAX_TAPS : L;
    s->mu = mu;
    s->eps = eps;
}

float nlms_f32_process(NlmsF32 *s, float far, float mic) {
    const int L = s->L;
    /* drop the oldest sample from the energy, add the newest */
    float oldest = s->x[s->pos + L - 1];
    s->energy += far * far - oldest * oldest;
    if (s->energy < 0.0f) s->energy = 0.0f;          /* guard against rounding drift */

    /* newest sample at x[pos]; store it twice so x[pos .. pos+L-1] is always contiguous */
    s->pos = (s->pos == 0) ? L - 1 : s->pos - 1;
    s->x[s->pos] = far;
    s->x[s->pos + L] = far;
    const float *xv = &s->x[s->pos];

    float y = 0.0f;
    for (int k = 0; k < L; k++) y += s->w[k] * xv[k];
    float e = mic - y;

    float g = s->mu * e / (s->energy + s->eps);
    for (int k = 0; k < L; k++) s->w[k] += g * xv[k];
    return e;
}

void nlms_f32_process_buffer(NlmsF32 *s, const float *far, const float *mic,
                             float *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = nlms_f32_process(s, far[i], mic[i]);
}

/* ================= fixed-point version ================= */

static int16_t sat16(int64_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

void nlms_q15_init(NlmsQ15 *s, int L, int32_t mu_q15, int64_t eps_q30) {
    memset(s, 0, sizeof(*s));
    s->L = (L > AEC_MAX_TAPS) ? AEC_MAX_TAPS : L;
    s->mu_q15 = mu_q15;
    s->eps_q30 = eps_q30 > 0 ? eps_q30 : 1;
}

int16_t nlms_q15_process(NlmsQ15 *s, int16_t far, int16_t mic) {
    const int L = s->L;
    int32_t oldest = s->x[s->pos + L - 1];
    s->energy_q30 += (int64_t)far * far - (int64_t)oldest * oldest;   /* Q15*Q15 = Q30 */
    if (s->energy_q30 < 0) s->energy_q30 = 0;

    s->pos = (s->pos == 0) ? L - 1 : s->pos - 1;
    s->x[s->pos] = far;
    s->x[s->pos + L] = far;
    const int16_t *xv = &s->x[s->pos];

    /* y = sum w*x : Q30 * Q15 = Q45, accumulated in 64 bits, then back to Q15 */
    int64_t acc = 0;
    for (int k = 0; k < L; k++) acc += (int64_t)s->w[k] * xv[k];
    int64_t y_q15 = (acc + ((int64_t)1 << 29)) >> 30;                 /* rounded */
    int64_t e_q15 = (int64_t)mic - y_q15;
    if (e_q15 > 65535) e_q15 = 65535;            /* keep the update bounded */
    if (e_q15 < -65536) e_q15 = -65536;

    /* g = mu * e / (energy + eps), computed in Q30 with one 64-bit division */
    int64_t num_q30 = (int64_t)s->mu_q15 * e_q15;                     /* Q15*Q15 = Q30 */
    int64_t g_q30 = (num_q30 << 30) / (s->energy_q30 + s->eps_q30);   /* Q30 */

    /* w += g * x : Q30 * Q15 = Q45 -> shift 15 -> Q30 */
    for (int k = 0; k < L; k++) {
        int64_t upd = (g_q30 * xv[k] + (1 << 14)) >> 15;
        int64_t nw = (int64_t)s->w[k] + upd;
        if (nw > INT32_MAX) nw = INT32_MAX;
        if (nw < INT32_MIN) nw = INT32_MIN;
        s->w[k] = (int32_t)nw;
    }
    return sat16(e_q15);
}

void nlms_q15_process_buffer(NlmsQ15 *s, const int16_t *far, const int16_t *mic,
                             int16_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = nlms_q15_process(s, far[i], mic[i]);
}
