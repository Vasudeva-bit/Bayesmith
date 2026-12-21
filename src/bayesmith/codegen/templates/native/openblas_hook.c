
/* Appended only to the private OpenBLAS build. Same ABI and build flags as dispatch. */
void bayesmith_knobs(int *values, int set) {
    gotoblas_dynamic_init();
    if (set) {
        gotoblas->sgemm_p = values[0];
        gotoblas->sgemm_q = values[1];
        gotoblas->sgemm_r = values[2];
    }
    values[0] = gotoblas->sgemm_p;
    values[1] = gotoblas->sgemm_q;
    values[2] = gotoblas->sgemm_r;
    values[3] = gotoblas->sgemm_unroll_m;
    values[4] = gotoblas->sgemm_unroll_n;
}
