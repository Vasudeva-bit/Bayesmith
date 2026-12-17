// Small, independent single-precision GEMM. P, Q, R tile M, K, N respectively.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>

enum { M = 401, K = 521, N = 601 };
static float a[M][K], b[K][N], c[M][N];

static int smaller(int x, int y) { return x < y ? x : y; }

static double seconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec * 1e-9;
}

int main(void) {
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k)
            a[i][k] = (i % 7 + 1) * (k % 3 + 1);
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < N; ++j)
            b[k][j] = (j % 5 + 1) * (k % 4 + 1);

    double start = seconds();
    for (int ii = 0; ii < M; ii += P)
        for (int kk = 0; kk < K; kk += Q)
            for (int jj = 0; jj < N; jj += R)
                for (int i = ii; i < smaller(ii + P, M); ++i)
                    for (int k = kk; k < smaller(kk + Q, K); ++k)
                        for (int j = jj; j < smaller(jj + R, N); ++j)
                            c[i][j] += a[i][k] * b[k][j];
    double elapsed = seconds() - start;

    // Separable inputs give an exact integer reference for every output element.
    int dot = 0;
    for (int k = 0; k < K; ++k)
        dot += (k % 3 + 1) * (k % 4 + 1);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j)
            if (c[i][j] != (i % 7 + 1) * (j % 5 + 1) * dot) {
                puts("{\"status\":\"CORRECTNESS_FAIL\"}");
                return 0;
            }
    printf("%.9g\n", 2.0 * M * K * N / elapsed / 1e9);
    return 0;
}
