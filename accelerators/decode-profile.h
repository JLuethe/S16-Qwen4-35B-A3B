// CPU-only diagnostic. Buffer per-node timings until llama_process returns.
#include <sys/resource.h>
struct OpSample {
    const char *op;
    char name[GGML_MAX_NAME];
    int fused;
    double elapsed;
};
static OpSample profile[32768];
static int used;
extern "C" void x2_record(const ggml_tensor *node,int fused,double elapsed){
    require(used<int(sizeof(profile)/sizeof(*profile)) && elapsed>=0);
    auto &s=profile[used++];
    s.op=ggml_op_name(node->op);
    auto w=node->src[0];
    bool matrix=node->op==GGML_OP_MUL_MAT || node->op==GGML_OP_MUL_MAT_ID;
    if(matrix && w && *w->name) std::memcpy(s.name,w->name,sizeof(s.name));
    else {s.name[0]='-';s.name[1]=0;}
    s.fused=fused;
    s.elapsed=elapsed;
}
static void dump_profile(int prompt,int step,double wall){
    require(used>0);
    std::printf("wall %d %d %.3f %d\n",prompt,step,wall,used);
    for(int j=0;j<used;j++){
        auto &s=profile[j];
        std::printf("op %s %s %d %.3f\n",s.op,s.name,s.fused,s.elapsed);
    }
}
