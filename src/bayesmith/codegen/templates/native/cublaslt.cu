// BF16 column-major GEMM, FP32 accumulation and output. One shape per study.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

#define CHECK(expr) do { int rc = (int)(expr); if (rc) { \
    fprintf(stderr,"%s failed with status %d\n",#expr,rc); return 2; } } while(0)

int main(int argc, char **argv) {
    if (argc!=6) return 1;
    const bool probe = !strcmp(argv[1],"--probe");
    const int m=atoi(argv[2]), n=atoi(argv[3]), k=atoi(argv[4]), mb=atoi(argv[5]);
    if (m<1 || n<1 || k<1 || m>8192 || n>8192 || k>8192 || mb<0 || mb>4096) return 1;
    const size_t limit=(size_t)mb<<20;
    cudaDeviceProp dev{};
    CHECK(cudaGetDeviceProperties(&dev,0));
    cublasLtHandle_t h;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a,b,c;
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtCreate(&h));
    CHECK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    CHECK(cublasLtMatrixLayoutCreate(&a,CUDA_R_16BF,m,k,m));
    CHECK(cublasLtMatrixLayoutCreate(&b,CUDA_R_16BF,k,n,k));
    CHECK(cublasLtMatrixLayoutCreate(&c,CUDA_R_32F,m,n,m));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                               &limit,sizeof(limit)));
    cublasLtMatmulHeuristicResult_t choices[64]{};
    int count=0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(h,op,a,b,c,c,pref,64,choices,&count));
    int selected=-1, valid=0;
    if (probe) printf("{\"choices\":[");
    for (int i=0; i<count; ++i) {
        cublasLtMatmulHeuristicResult_t checked{};
        if (choices[i].state!=CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoCheck(h,op,a,b,c,c,&choices[i].algo,&checked)!=CUBLAS_STATUS_SUCCESS ||
            checked.state!=CUBLAS_STATUS_SUCCESS || checked.workspaceSize>limit) continue;
        // Match the serialized descriptor, GPU and library version across processes.
        auto tag=std::to_string(cublasLtGetVersion());
        char hex[3];
        for (auto byte : dev.uuid.bytes) {
            snprintf(hex,3,"%02x",(unsigned char)byte);
            tag+=hex;
        }
        tag+="-";
        const auto *bytes=reinterpret_cast<const unsigned char*>(&choices[i].algo);
        for (size_t j=0;j<sizeof(choices[i].algo);++j) {
            snprintf(hex,3,"%02x",bytes[j]);
            tag+=hex;
        }
        if (probe) printf("%s\"%s\"",valid?",":"",tag.c_str());
        else if (tag==argv[1] && selected<0) selected=i;
        ++valid;
    }
    if (probe) {
        printf("],\"compute_capability\":\"%d.%d\"}\n",dev.major,dev.minor);
        return 0;
    }
    if (selected<0) { fprintf(stderr,"Device, cuBLASLt or heuristic set changed. Rebuild.\n"); return 3; }
    std::vector<__nv_bfloat16> A(m*k),B(k*n);
    std::vector<float> C(m*n);
    for (int t=0;t<k;t++) {
        for (int i=0;i<m;i++) A[t*m+i]=__float2bfloat16(((i%31+3)*(t%101+5)%13)-6);
        for (int j=0;j<n;j++) B[j*k+t]=__float2bfloat16(((j%37+7)*(t%103+2)%17)-8);
    }
    void *da,*db,*dc,*scratch=nullptr;
    CHECK(cudaMalloc(&da,A.size()*sizeof(A[0])));
    CHECK(cudaMalloc(&db,B.size()*sizeof(B[0])));
    CHECK(cudaMalloc(&dc,C.size()*sizeof(float)));
    if (limit) CHECK(cudaMalloc(&scratch,limit));
    CHECK(cudaMemcpy(da,A.data(),A.size()*sizeof(A[0]),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db,B.data(),B.size()*sizeof(B[0]),cudaMemcpyHostToDevice));
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    const float alpha=1, beta=0;
    for (int i=0;i<12;i++) {
        if (i==2) CHECK(cudaEventRecord(start));
        CHECK(cublasLtMatmul(h,op,&alpha,da,a,db,b,&beta,dc,c,dc,c,
                            &choices[selected].algo,scratch,limit,0));
    }
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    float ms;
    CHECK(cudaEventElapsedTime(&ms,start,end));
    CHECK(cudaMemcpy(C.data(),dc,C.size()*sizeof(float),cudaMemcpyDeviceToHost));
    int ref[31][37]={};
    for (int i=0;i<31;i++) for(int j=0;j<37;j++) for(int t=0;t<k;t++)
        ref[i][j]+=(((i+3)*(t%101+5)%13)-6)*(((j+7)*(t%103+2)%17)-8);
    for (int i=0;i<m;i++) for(int j=0;j<n;j++) if(C[j*m+i]!=ref[i%31][j%37]) {
        puts("{\"status\":\"CORRECTNESS_FAIL\",\"error_message\":\"BF16 reference mismatch\"}");
        return 0;
    }
    if (!(ms>0)) return 4;
    printf("{\"objective\":%.10g,\"metrics\":{\"workspace_bytes\":%zu,\"checked\":true}}\n",
           ms/10,choices[selected].workspaceSize);
    return 0;
}
