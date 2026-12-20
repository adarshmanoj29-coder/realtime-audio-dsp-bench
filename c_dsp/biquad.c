#include "biquad.h"
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void biquad_init_highpass(BiquadFilter* f, double sample_rate, double cutoff_hz, double q) {
    double w0 = 2.0 * M_PI * cutoff_hz / sample_rate;
    double cos_w0 = cos(w0);
    double sin_w0 = sin(w0);
    double alpha = sin_w0 / (2.0 * q);

    double a0 = 1.0 + alpha;
    f->b0 = ((1.0 + cos_w0) * 0.5) / a0;
    f->b1 = -(1.0 + cos_w0) / a0;
    f->b2 = ((1.0 + cos_w0) * 0.5) / a0;
    f->a1 = (-2.0 * cos_w0) / a0;
    f->a2 = (1.0 - alpha) / a0;

    biquad_reset(f);
}

void biquad_reset(BiquadFilter* f) {
    f->z1 = 0.0;
    f->z2 = 0.0;
}

double biquad_process_sample(BiquadFilter* f, double x) {
    double y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}

void biquad_process_buffer(BiquadFilter* f, const double* input, double* output, size_t n) {
    for (size_t i = 0; i < n; i++) {
        output[i] = biquad_process_sample(f, input[i]);
    }
}

double compute_rms(const double* buffer, size_t n) {
    if (n == 0) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        sum += buffer[i] * buffer[i];
    }
    return sqrt(sum / (double)n);
}
