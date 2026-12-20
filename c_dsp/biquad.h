#ifndef BIQUAD_H
#define BIQUAD_H

#include <stddef.h>

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT
#endif

typedef struct {
    double b0, b1, b2;
    double a1, a2;
    double z1, z2; // delay states (Direct Form II Transposed)
} BiquadFilter;

EXPORT void biquad_init_highpass(BiquadFilter* f, double sample_rate, double cutoff_hz, double q);
EXPORT void biquad_reset(BiquadFilter* f);
EXPORT double biquad_process_sample(BiquadFilter* f, double x);
EXPORT void biquad_process_buffer(BiquadFilter* f, const double* input, double* output, size_t n);
EXPORT double compute_rms(const double* buffer, size_t n);

#endif
