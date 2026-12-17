#ifndef PYNTO_KERNELS_H
#define PYNTO_KERNELS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _MSC_VER
#define PT_RESTRICT __restrict
#else
#define PT_RESTRICT restrict
#endif

typedef enum {
    PT_ID, PT_ADD, PT_SUB, PT_MUL, PT_DIV, PT_POW, PT_MOD,
    PT_AVG, PT_STD, PT_VAR, PT_MIN, PT_MAX, PT_MED,
    PT_LAG, PT_DIF, PT_RET, PT_EWM, PT_EWV, PT_EWS, PT_ZSC,
    PT_NEG, PT_INV, PT_ABS, PT_SQRT, PT_LOG, PT_EXP, PT_LNOT,
    PT_EXPM1, PT_LOG1P, PT_SIGN, PT_INC, PT_DEC,
    PT_GREATER, PT_GREATER_EQUAL, PT_LESS, PT_LESS_EQUAL,
    PT_NOT_EQUAL, PT_EQUAL, PT_COALESCE, PT_DIV_LAST, PT_SUB_LAST,
    PT_ZERO_FIRST, PT_ZERO_TO_NA, PT_IS_NA, PT_RANK, PT_PERCENTILE, PT_NTILE,
    PT_COV, PT_COR, PT_SYNC,
    PT_OP_COUNT
} PtOp;

typedef enum { PT_ELEMENT, PT_REDUCTION, PT_SCAN, PT_ROLLING } PtMode;

typedef struct {
    const char *data;
    ptrdiff_t stride;
    const ptrdiff_t *indices;
} PtColumn;

typedef struct {
    char *data;
    ptrdiff_t rows, columns, row_stride, column_stride;
    const ptrdiff_t *indices;
    ptrdiff_t row_offset;
} PtArray;

typedef struct {
    PtOp op;
    PtMode mode;
    ptrdiff_t window;
    int ignore_nans, ascending;
    double argument;
} PtKernel;

typedef struct {
    unsigned char *data;
    size_t size, used;
} PtWorkspace;

static inline double pt_get(PtColumn column, ptrdiff_t row)
{
    double value;
    if (column.indices) row = column.indices[row];
    memcpy(&value, column.data + row * column.stride, sizeof(value));
    return value;
}

static inline void pt_put(PtArray out, ptrdiff_t row, ptrdiff_t column, double value)
{
    if (out.indices) {
        row = out.indices[row] - out.row_offset;
        if (row < 0) return;
    }
    memcpy(out.data + row * out.row_stride + column * out.column_stride,
           &value, sizeof(value));
}

const char *pt_op_name(PtOp op);
int pt_op_parse(const char *name);
size_t pt_workspace_size(ptrdiff_t rows, ptrdiff_t columns);
int pt_kernel_run(PtKernel kernel, const PtColumn *inputs,
                  ptrdiff_t rows, ptrdiff_t columns, PtArray out,
                  PtWorkspace workspace);

#endif
