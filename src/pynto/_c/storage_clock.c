#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#else
#include <time.h>
#endif
#include "storage.h"

double pt_store_clock(void)
{
#ifdef _WIN32
    LARGE_INTEGER counter, frequency;
    if (!QueryPerformanceCounter(&counter) || !QueryPerformanceFrequency(&frequency)) {
        PyErr_SetFromWindowsErr(0);
        return -1;
    }
    return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) < 0) {
        PyErr_SetFromErrno(PyExc_OSError);
        return -1;
    }
    return (double)value.tv_sec + (double)value.tv_nsec / 1e9;
#endif
}
