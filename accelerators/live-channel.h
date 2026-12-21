#pragma once
#include <cerrno>
#include <unistd.h>
#include <cstdlib>
#include <cstddef>
static bool channel(float *buf,size_t count,bool send) {
    int fd=std::atoi(std::getenv("Q4_LIVE_FD"));
    char *ptr=reinterpret_cast<char*>(buf);
    size_t bytes=count*sizeof(float);
    while(bytes) {
        ssize_t n=send ? write(fd,ptr,bytes) : read(fd,ptr,bytes);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) return false;
        ptr+=n;
        bytes-=n;
    }
    return true;
}
