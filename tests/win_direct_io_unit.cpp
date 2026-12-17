// Windows-only unit test of the unbuffered I/O of the compat layer (src/compat/win/qe_posix_win.cpp): open(O_DIRECT) is
// FILE_FLAG_NO_BUFFERING when the volume has at most 4 KB sectors (qe_win_fd_is_direct tells), aligned pread / pwrite,
// EINVAL for misaligned transfers, a short read at the end of the file, posix_fallocate / ftruncate without CRT zero writes.
// Built by hand with MSVC (no CUDA): cl /EHsc /FIsrc\compat\win\qe_win_compat.h /Isrc\compat\win tests\win_direct_io_unit.cpp
// src\compat\win\qe_posix_win.cpp. Exit 77 on another OS or on a volume without direct I/O.
#ifndef _WIN32
#include <cstdio>
int main() { printf("win_direct_io_unit: skipped (not Windows)\n"); return 77; }
#else
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <malloc.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

static int fails = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

static unsigned char pat(long long i) { return (unsigned char)((i * 31 + (i >> 12)) & 0xff); }

int main() {
    const char* t = getenv("QE_TEST_DIR");
    if (!t) t = getenv("TEMP");
    std::string path = std::string(t ? t : ".") + "\\win_direct_io_unit.bin";
    const long long N = 3 * 4096 + 1000;  // not a multiple of 4096
    const size_t BUF = 4 * 4096;
    unsigned char* buf = (unsigned char*)_aligned_malloc(BUF, 4096);
    EXPECT(buf != nullptr);

    // a file with a known pattern, written buffered (the tail is not aligned)
    {
        int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        EXPECT(fd >= 0);
        std::string d((size_t)N, 0);
        for (long long i = 0; i < N; i++) d[(size_t)i] = (char)pat(i);
        EXPECT(pwrite(fd, d.data(), d.size(), 0) == N);
        EXPECT(qe_win_fd_is_direct(fd) == 0);
        close(fd);
    }
    // the plain descriptor is not direct, the O_DIRECT one is (on a volume with <= 4 KB sectors)
    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    EXPECT(fd >= 0);
    const int direct = fd >= 0 && qe_win_fd_is_direct(fd);
    if (!direct) {
        fprintf(stderr, "win_direct_io_unit: this volume gave a buffered descriptor, skipping\n");
        return 77;
    }
    int plain = open(path.c_str(), O_RDONLY);
    EXPECT(plain >= 0 && qe_win_fd_is_direct(plain) == 0);

    // aligned read
    memset(buf, 0, BUF);
    EXPECT(pread(fd, buf, 8192, 4096) == 8192);
    bool ok = true;
    for (int i = 0; i < 8192; i++) ok &= buf[i] == pat(4096 + i);
    EXPECT(ok);
    // misaligned offset, length and buffer: EINVAL
    errno = 0;
    EXPECT(pread(fd, buf, 4096, 1) == -1 && errno == EINVAL);
    errno = 0;
    EXPECT(pread(fd, buf, 100, 0) == -1 && errno == EINVAL);
    errno = 0;
    EXPECT(pread(fd, buf + 1, 4096, 0) == -1 && errno == EINVAL);
    // the same reads are fine on the buffered descriptor
    EXPECT(pread(plain, buf + 1, 100, 1) == 100);
    // a short read at the end of the file: the bytes up to the end
    memset(buf, 0, BUF);
    EXPECT(pread(fd, buf, 4 * 4096, 2 * 4096) == N - 2 * 4096);
    ok = true;
    for (long long i = 0; i < N - 2 * 4096; i++) ok &= buf[i] == pat(2 * 4096 + i);
    EXPECT(ok);
    // at or past the end: 0
    EXPECT(pread(fd, buf, 4096, 4 * 4096) == 0);
    close(plain);
    close(fd);

    // aligned pwrite then pread on a direct read-write descriptor, a new file
    std::string p2 = std::string(t ? t : ".") + "\\win_direct_io_unit_rw.bin";
    fd = open(p2.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    EXPECT(fd >= 0 && qe_win_fd_is_direct(fd) == 1);
    for (size_t i = 0; i < BUF; i++) buf[i] = (unsigned char)(i * 7 + 3);
    EXPECT(pwrite(fd, buf, BUF, 4096) == (ssize_t)BUF);
    unsigned char* b2 = (unsigned char*)_aligned_malloc(BUF, 4096);
    memset(b2, 0, BUF);
    EXPECT(pread(fd, b2, BUF, 4096) == (ssize_t)BUF && memcmp(buf, b2, BUF) == 0);
    errno = 0;
    EXPECT(pwrite(fd, buf, 100, 0) == -1 && errno == EINVAL);

    // posix_fallocate / ftruncate to a non-aligned size: zeros read back, no CRT write
    const long long G = 10 * 4096 + 777;
    EXPECT(posix_fallocate(fd, 0, G) == 0);
    struct stat st;
    EXPECT(fstat(fd, &st) == 0 && st.st_size == G);
    memset(b2, 0xAA, BUF);
    EXPECT(pread(fd, b2, 4096, 8 * 4096) == 4096);  // inside the grown part
    ok = true;
    for (int i = 0; i < 4096; i++) ok &= b2[i] == 0;
    EXPECT(ok);
    memset(b2, 0xAA, BUF);
    EXPECT(pread(fd, b2, 4 * 4096, 9 * 4096) == G - 9 * 4096);  // short read at the new end
    ok = true;
    for (long long i = 0; i < G - 9 * 4096; i++) ok &= b2[i] == 0;
    EXPECT(ok);
    // the written block is intact
    memset(b2, 0, BUF);
    EXPECT(pread(fd, b2, BUF, 4096) == (ssize_t)BUF && memcmp(buf, b2, BUF) == 0);
    EXPECT(ftruncate(fd, 5000) == 0);
    EXPECT(fstat(fd, &st) == 0 && st.st_size == 5000);
    EXPECT(ftruncate(fd, 20000) == 0);
    EXPECT(fstat(fd, &st) == 0 && st.st_size == 20000);
    close(fd);

    // O_DIRECT on a missing file fails like a plain open (no silent create)
    errno = 0;
    EXPECT(open((p2 + ".missing").c_str(), O_RDONLY | O_DIRECT) == -1 && errno == ENOENT);

    _aligned_free(buf);
    _aligned_free(b2);
    unlink(path.c_str());
    unlink(p2.c_str());
    if (fails) {
        fprintf(stderr, "win_direct_io_unit: %d failures\n", fails);
        return 1;
    }
    printf("win_direct_io_unit: all passed\n");
    return 0;
}
#endif
