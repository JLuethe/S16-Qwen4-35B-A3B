// Isolated CPU fixture for two shared activation slots, no DSP needed.
#include "multi-link.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

struct Pair {
    std::unique_ptr<Slot[]> slots{new Slot[2]};
    int owner[2]={-1,-1};
    bool ready[2]={};
    void send(int id) {
        int k=id%2;
        if(owner[k]!=-1) throw std::logic_error("slot busy");
        owner[k]=id;
        ready[k]=false;
        std::fill_n(slots[k].input,4*2048,float(id));
        std::fill_n(slots[k].output,4*12288,std::numeric_limits<float>::quiet_NaN());
    }
    void finish(int id, bool ok=true){
        int k=id%2;
        if(owner[k]!=id || ready[k] || !ok) throw std::logic_error("invalid completion");
        std::fill_n(slots[k].output,4*columns(id%40),slots[k].input[0]+1);
        ready[k]=true;
    }
    void take(int id){
        int k=id%2;
        if(owner[k]!=id || !ready[k]) throw std::logic_error("stale read");
        auto p=slots[k].output;
        int n=4*columns(id%40);
        assert(std::all_of(p,p+n,[id](float x){return x==id+1;}));
        assert(std::all_of(p+n,p+4*12288,[](float x){return std::isnan(x);}));
        owner[k]=-1;
    }
};
template<class F> void reject(F f){
    try {f();} catch(const std::logic_error &) {return;}
    std::abort();
}
int main(){
    Pair p;
    for(int i=0;i<1000;i+=2){
        p.send(i);p.send(i+1);
        reject([&]{p.send(i+2);});
        reject([&]{p.take(i);});
        reject([&]{p.finish(i+2);});
        p.finish(i+1);p.take(i+1);
        p.finish(i);p.take(i);
        reject([&]{p.take(i);});
    }
    p.send(1000);
    reject([&]{p.finish(1000,false);});
    reject([&]{p.take(1000);});
}
