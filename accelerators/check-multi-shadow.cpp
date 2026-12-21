// Exercise the actual observer over a socket pair without loading a model or DSP.
#define main unused_host
#include "multi-host.cpp"
#undef main
#include <sys/socket.h>
int main(){
    int fd[2];
    require(!socketpair(AF_UNIX,SOCK_STREAM,0,fd));
    require(!setenv("Q4_LIVE_FD",std::to_string(fd[0]).c_str(),1));
    static Slot slots[2];
    alignas(256) static float x[16*2048], y[16*12288];
    ggml_init_params params{1<<20,nullptr,true};
    auto ctx=ggml_init(params);
    require(ctx);
    auto src=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2048,16);
    src->buffer=ggml_backend_cpu_buffer_from_ptr(x,sizeof(x));
    src->data=x;
    for(int mode=0;mode<2;mode++) for(int mask=mode?0:-1;mask<16;mask++){
        Sample s{slots,4};
        s.enabled=s.hybrid=true;
        if(mode) s.split=mask; else s.shadow=mask;
        s.ref.resize(s.depth);
        calls=0;
        for(int l=0;l<4;l++){
            auto w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,2048,columns(l));
            ggml_set_name(w,weight(l).c_str());
            ggml_set_name(src,("hc_mixed-"+std::to_string(l)).c_str());
            auto dst=ggml_mul_mat(ctx,w,src);
            dst->buffer=ggml_backend_cpu_buffer_from_ptr(y,sizeof(y));
            dst->data=y;
            std::fill_n(x,16*2048,float(l+1));
            require(observe(src,true,&s) && observe(src,false,&s));
            bool sent=!mode || (mask&(1<<l));
            bool reserved=sent && (mode || mask<0);
            float tag=-1;
            require(read(fd[1],&tag,4)==4 && tag==(sent?l:-2-l));
            auto &slot=slots[l%2];
            if(sent) require(!memcmp(slot.input,x+12*2048,sizeof(slot.input)));
            int n=4*columns(l);
            std::fill_n(y,4*n,2.f);
            require(x2_prefix_rows(dst,0)==(reserved?12:0));
            if(reserved) std::fill_n(y+3*n,n,NAN);
            std::fill_n(slot.output,n,3.f);
            if(sent) require(write(fd[1],&tag,4)==4);
            require(observe(dst,true,&s) && observe(dst,false,&s));
            for(int k=0;k<4*n;k++)
                require(y[k]==((k>=3*n && (mask<0 || (mask&(1<<l))))?3.f:2.f));
            ggml_backend_buffer_free(dst->buffer);
        }
        require(s.l==4 && s.ticket==4 && !s.pending);
    }
    ggml_backend_buffer_free(src->buffer);
    ggml_free(ctx);
    close(fd[0]); close(fd[1]);
}
