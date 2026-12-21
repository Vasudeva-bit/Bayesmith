/* LP64, single-threaded OpenBLAS on x86-64. One process per configuration. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "cblas.h"
#ifdef TEST_DOUBLE
typedef double real;
#define multiply cblas_dgemm
#else
typedef float real;
#define multiply cblas_sgemm
#endif
extern void bayesmith_knobs(int *, int);

static double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(2);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Small integer inputs make exact comparison possible, even for FP32.
   Cache the independent dot products for each periodic row/column pair. */
static double measure(int m, int n, int k) {
    if (m < 1 || n < 1 || k < 1 || m > 8192 || n > 8192 || k > 8192) exit(2);
    real *a = malloc(sizeof(real)*m*k), *b = malloc(sizeof(real)*k*n);
    real *c = malloc(sizeof(real)*m*n);
    if (!a || !b || !c) exit(3);
    for (int i=0; i<m; ++i)
        for (int t=0; t<k; ++t) a[i*k+t] = ((i%31+3)*(t%101+5)%13)-6;
    for (int t=0; t<k; ++t)
        for (int j=0; j<n; ++j) b[t*n+j] = ((j%37+7)*(t%103+2)%17)-8;
    int ref[31][37] = {{0}};
    for (int i=0; i<31 && i<m; ++i)
        for (int j=0; j<37 && j<n; ++j)
            for (int t=0; t<k; ++t) ref[i][j] += (int)a[i*k+t]*(int)b[t*n+j];
    double start = 0;
    for (int repeat=0; repeat<4; ++repeat) {
        if (repeat==1) start=seconds();
        multiply(CblasRowMajor, CblasNoTrans, CblasNoTrans, m,n,k,1,a,k,b,n,0,c,n);
    }
    double elapsed=(seconds()-start)/3;
    for (int i=0; i<m; ++i) for (int j=0; j<n; ++j)
        if (c[i*n+j]!=ref[i%31][j%37]) {
            puts("{\"status\":\"CORRECTNESS_FAIL\",\"error_message\":\"GEMM reference mismatch\"}");
            exit(0);
        }
    free(a); free(b); free(c);
    if (!(elapsed>0)) exit(4);
    return 2e-9*m*n*k/elapsed;
}

int main(int argc, char **argv) {
    int stock[5]={0}, point[5]={0};
    bayesmith_knobs(stock,0);
    if (argc==2 && !strcmp(argv[1],"--probe")) {
        printf("{\"stock\":[%d,%d,%d],\"unroll\":[%d,%d],\"core\":\"%s\"}\n",
               stock[0],stock[1],stock[2],stock[3],stock[4],openblas_get_corename());
        return 0;
    }
    if (argc<7 || (argc-4)%3 || stock[3]<=0) return 2;
    for (int i=0; i<3; ++i) {
        point[i]=atoi(argv[i+1]);
        int stride=i==0?stock[3]:16;
        if (point[i]<1 || point[i]>stock[i] || (stock[i]-point[i])%stride) return 2;
    }
    bayesmith_knobs(point,1);
    for (int i=0; i<3; ++i) if (point[i]!=atoi(argv[i+1])) return 2;
    double total=0;
    for (int i=4; i<argc; i+=3)
        total+=log(measure(atoi(argv[i]),atoi(argv[i+1]),atoi(argv[i+2])));
    printf("{\"objective\":%.10g,\"metrics\":{\"core\":\"%s\",\"shapes\":%d,\"checked\":true}}\n",
           exp(total/((argc-4)/3)),openblas_get_corename(),(argc-4)/3);
    return 0;
}
