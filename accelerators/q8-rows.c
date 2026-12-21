// Requires the ARM i8mm ggml-cpu build. Run on i8mm hardware only.
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <sys/auxv.h>
#include <asm/hwcap.h>
extern void ggml_cpu_init(void);
extern void ggml_vec_dot_q8_0_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int);
typedef struct { _Float16 d; int8_t q[32]; } block;
_Static_assert(sizeof(block)==34,"Q8_0");
static uint32_t seed=42;
static unsigned draw(void) { return (seed=1664525*seed+1013904223)>>8; }

int main(void) {
    if (!(getauxval(AT_HWCAP2)&HWCAP2_I8MM)) return 77;
    ggml_cpu_init();
    puts("scale,outputs,different,max_diff,max_one_error,max_two_error,one_closer,two_closer");
    for(int mode=0;mode<2;mode++){
        double gap=0,e1=0,e2=0;
        int diff=0,a=0,b=0;
        for(int trial=0;trial<256;trial++){
            block rows[4][64];
            for(int r=0;r<4;r++)for(int k=0;k<64;k++){
                rows[r][k].d=mode?(1+draw()%1000)*.00001f:.0078125f;
                for(int i=0;i<32;i++) rows[r][k].q[i]=(int)(draw()%255)-127;
            }
            float z[32]={NAN,NAN,[16]=NAN,[17]=NAN};
            ggml_vec_dot_q8_0_q8_0(2048,z,16,rows,sizeof rows[0],rows+2,sizeof rows[0],2);
            for(int i=0;i<2;i++)for(int j=0;j<2;j++){
                block *x=rows[i],*y=rows[2+j];
                float one,two=z[16*j+i];
                ggml_vec_dot_q8_0_q8_0(2048,&one,0,x,0,y,0,1);
                double ref=0,mass=0;
                for(int k=0;k<64;k++){
                    int dot=0;
                    for(int l=0;l<32;l++) dot+=x[k].q[l]*y[k].q[l];
                    double v=dot*(double)x[k].d*y[k].d;
                    ref+=v;
                    mass+=fabs(v);
                }
                double u=fabs(one-ref),v=fabs(two-ref);
                if(!isfinite(one)||!isfinite(two)||fmax(u,v)>1e-5*mass) return 1;
                e1=fmax(e1,u); e2=fmax(e2,v); gap=fmax(gap,fabs(one-two));
                diff+=one!=two; a+=u<v; b+=v<u;
            }
        }
        printf("%s,1024,%d,%.9g,%.9g,%.9g,%d,%d\n",mode?"varying":"fixed",diff,gap,e1,e2,a,b);
        if(!mode && (diff||e1||e2)) return 2;
    }
}
