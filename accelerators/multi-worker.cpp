// Reuse the pinned loader and teardown code in this private worker only.
#define main original_tail_main
#define X2_RELEASE_WORKER
#include "async-tail.cpp"
#undef main
#include "multi-link.h"

struct Job {
    ggml_context *ctx=nullptr;
    ggml_backend_buffer_t buf=nullptr;
    ggml_tensor *x,*y;
    ggml_cgraph *graph;
    ~Job(){ if(buf) ggml_backend_buffer_free(buf); if(ctx) ggml_free(ctx); }
    void prepare(ggml_backend_t be,const char *path,int l,int rows) {
        auto name=weight(l);
        Shape s{name.c_str(),2048,columns(l)};
        auto bytes=load(path,s);
        ctx=ggml_init({1024*1024,nullptr,true});
        check(ctx,"ggml context");
        auto w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,s.k,s.n);
        ggml_set_name(w,name.c_str());
        x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,s.k,rows);
        y=ggml_mul_mat(ctx,w,x);
        check(ggml_backend_dev_supports_op(ggml_backend_get_device(be),y),"unsupported projection");
        graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,y);
        buf=ggml_backend_alloc_ctx_tensors(ctx,be);
        check(buf && ggml_nbytes(w)==bytes.size(),"buffer");
        ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
    }
};

int main(int argc,char **argv) {
    if(argc!=4) return 2;
    const int depth=std::stoi(argv[2]), samples=std::stoi(argv[3]);
    if(depth<1 || depth>40 || samples<1 || samples>4) return 2;
    const char *mask=std::getenv("X2_SPLIT_MASK");
    const int split=mask?std::stoi(mask):-1;
    if(mask && (depth!=4 || split<0 || split>15 || std::to_string(split)!=mask ||
                std::getenv("X2_ADAPT") || std::getenv("X2_SHADOW_MASK"))) return 2;
    auto slots=transfer_slots();
    ggml_backend_load_all_from_path(std::getenv("LAB_LIB"));
    auto dev=ggml_backend_dev_by_name("HTP0");
    check(dev,"HTP0");
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev,&props);
    std::fprintf(stderr,"transfer staged host_import_capable=%d\n", int(props.caps.buffer_from_host_ptr));
    auto backend=ggml_backend_dev_init(dev,nullptr);
    check(backend,"init");
    auto reg=ggml_backend_dev_backend_reg(dev);
    int ticket=0;
    const bool trace=std::getenv("X2_TRACE_QUEUE");
    struct Timing { int ticket; Clock::time_point receive,upload,dispatch,ready,download; };
    std::vector<Timing> timings;
    if(trace) timings.reserve(samples*depth);
    {
        Job jobs[40];
        for(int i=0;i<depth;i++) if(split<0 || (split&(1<<i))) jobs[i].prepare(backend,argv[1],i,4);
        ggml_backend_synchronize(backend);
        float ready=-1;
        check(channel(&ready,1,true),"ready");
        for(int r=0;r<samples;r++) for(int i=0;i<depth;i++,ticket++) {
            auto &job=jobs[i];
            auto &slot=slots[ticket%2];
            float seq=-1;
            check(channel(&seq,1,false),"ticket");
            if(split>=0 && !(split&(1<<i))){
                check(seq==-2-ticket,"expected CPU-only layer");
                continue;
            }
            if(seq==-2-ticket && std::getenv("X2_ADAPT")) continue;
            check(seq==ticket,"sequence");
            auto received=trace?Clock::now():Clock::time_point{};
            ggml_backend_tensor_set(job.x,slot.input,0,ggml_nbytes(job.x));
            auto start=Clock::now();
            check(ggml_backend_graph_compute_async(backend,job.graph)==GGML_STATUS_SUCCESS,"dispatch");
            auto dispatched=trace?Clock::now():Clock::time_point{};
            ggml_backend_synchronize(backend);
            auto ready_time=trace?Clock::now():Clock::time_point{};
            ggml_backend_tensor_get(job.y,slot.output,0,ggml_nbytes(job.y));
            auto downloaded=Clock::now();
            slot.elapsed=us(start,downloaded);
            if(trace) timings.push_back({ticket,received,start,dispatched,ready_time,downloaded});
            check(channel(&seq,1,true),"ack");
        }
    }
    for(const auto &t:timings){
        auto epoch=Clock::time_point{};
        std::fprintf(stderr,"worker_ticket %d %.3f %.3f %.3f %.3f %.3f\n",t.ticket,
            us(epoch,t.receive),us(epoch,t.upload),us(epoch,t.dispatch),us(epoch,t.ready),us(epoch,t.download));
    }
    ggml_backend_free(backend);
    release_worker_registry(reg);
}
