#pragma once
#include <sys/mman.h>
#include <string>
#include <cstdlib>
struct Slot { float input[4*2048],output[4*12288]; double elapsed; };
static Slot *transfer_slots() {
    void *p=mmap(nullptr,2*sizeof(Slot),PROT_READ|PROT_WRITE,MAP_SHARED,std::stoi(std::getenv("Q4_MAP_FD")),0);
    if(p==MAP_FAILED) std::abort();
    return static_cast<Slot*>(p);
}
static int columns(int i){ return i%4==3?8192:12288; }
static std::string weight(int i) {
    return "blk."+std::to_string(i)+(i%4==3?".attn_q.weight":".attn_qkv_gate.weight");
}
