#pragma once
// [win-commit] Windows: the engine's cards for the host-memory guard's commit view (host_mem.h available(): the lesser of
// free RAM and the commit's room less these cards' free VRAM), and one start-up line. Called at qe_create, after
// qe_cuda_sched_init (a bus id query creates no context). Elsewhere a no-op.
#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "host_mem.h"

inline void qe_win_commit_init(const char* devices, const char* tag) {
#ifdef _WIN32
    std::vector<std::string> bus;
    std::stringstream ss(devices && *devices ? devices : "0");
    for (std::string x; std::getline(ss, x, ',');) {
        char b[32] = {};
        if (cudaDeviceGetPCIBusId(b, sizeof b, std::stoi(x)) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        if (std::find(bus.begin(), bus.end(), b) == bus.end()) bus.push_back(b);  // (a card listed twice counts once)
    }
    qe_hostmem::win_cards_loaded() = false;  // (a later engine in this process loads again)
    const bool ok = !bus.empty() && qe_hostmem::set_win_cards(bus);
    const double gb = 1e9, lim = (double)(qe_hostmem::meminfo_kb("CommitLimit") << 10) / gb,
                 cav = (double)(qe_hostmem::meminfo_kb("CommitAvailable") << 10) / gb,
                 ram = (double)(qe_hostmem::meminfo_kb("MemAvailable") << 10) / gb;
    if (ok)
        printf("%s: host memory: free RAM %.1f GB, commit %.1f GB free of %.1f GB, the cards' free VRAM %.1f GB (WDDM charges VRAM "
               "to commit): the memory guards count the lesser of free RAM and free commit less that VRAM (a larger pagefile "
               "raises the commit limit)\n",
               tag, ram, cav, lim, qe_hostmem::win_vram_free() / gb);
    else
        printf("%s: host memory: free RAM %.1f GB, commit %.1f GB free of %.1f GB; the cards' free VRAM not readable (NVML): the "
               "memory guards count the lesser of free RAM and free commit\n", tag, ram, cav, lim);
    fflush(stdout);
#else
    (void)devices, (void)tag;
#endif
}
