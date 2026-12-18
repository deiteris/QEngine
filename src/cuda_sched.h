#pragma once
// [cuda-sched] QE_CUDA_BLOCKING_SYNC=1: a host thread that waits for a card (stream, event or device synchronize) sleeps
// until the card signals (cudaDeviceScheduleBlockingSync) instead of CUDA's default for a process with fewer contexts than
// logical CPUs: spinning, about a full core while the GPU works (measured on Windows, one RTX 3090, 27B decode: 0.83 cores
// of the waiting thread in nvcuda64.dll). The flags must be set before a card's context exists, so this runs first in
// qe_create, for the cards the engine was given only (initializing another card would create a context on it). Off by
// default: a sleeping thread wakes later than a spinning one, once per synchronize.
#include <cstdio>
#include <sstream>
#include <string>

#include <cuda_runtime.h>

#include "env.h"

// the flag of an event the host waits on (cudaEventSynchronize): the device flag above does not cover the event waits of the
// 27B's decode steps (measured: still about a core in nvcuda64.dll per decoding thread), the event's own flag does
inline unsigned qe_cuda_wait_event_flags() { return env_int("QE_CUDA_BLOCKING_SYNC", 0) ? cudaEventBlockingSync : 0u; }

inline void qe_cuda_sched_init(const char* devices, const char* tag) {
    if (env_int("QE_CUDA_BLOCKING_SYNC", 0) == 0) return;
    std::stringstream ss(devices && *devices ? devices : "0");
    int n = 0, all = 0;
    for (std::string x; std::getline(ss, x, ',');) {
        const int d = std::stoi(x);
        all++;
        if (cudaInitDevice(d, cudaDeviceScheduleBlockingSync | cudaDeviceMapHost, cudaInitDeviceFlagsAreValid) == cudaSuccess) {
            n++;
        } else {  // (a context of this card that already exists keeps its flags)
            fprintf(stderr, "%s: QE_CUDA_BLOCKING_SYNC: card %d keeps its scheduling flags (%s)\n", tag, d,
                    cudaGetErrorString(cudaGetLastError()));
        }
    }
    printf("%s: CUDA blocking sync on %d of %d card(s) (QE_CUDA_BLOCKING_SYNC=1: threads waiting for a card sleep, no spinning)\n",
           tag, n, all);
    fflush(stdout);
}
