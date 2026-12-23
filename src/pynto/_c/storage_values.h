#ifndef PYNTO_STORAGE_VALUES_H
#define PYNTO_STORAGE_VALUES_H

#include <stdint.h>
#include <string.h>

static inline int pt_storage_little_endian(void)
{
    const uint16_t one = 1;
    return *(const unsigned char *)&one;
}

static inline uint64_t pt_storage_u64(const unsigned char *p)
{
    return (uint64_t)p[0] | (uint64_t)p[1] << 8 | (uint64_t)p[2] << 16
        | (uint64_t)p[3] << 24 | (uint64_t)p[4] << 32 | (uint64_t)p[5] << 40
        | (uint64_t)p[6] << 48 | (uint64_t)p[7] << 56;
}

static inline int64_t pt_storage_i64(const unsigned char *p)
{
    uint64_t bits = pt_storage_u64(p);
    int64_t value;
    memcpy(&value, &bits, 8);
    return value;
}

static inline double pt_storage_f64(const unsigned char *p)
{
    uint64_t bits = pt_storage_u64(p);
    double value;
    memcpy(&value, &bits, 8);
    return value;
}

#endif
