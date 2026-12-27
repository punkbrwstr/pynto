#include "kernels.h"
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>

/* The executor observes FP flags. Clang must not speculate arithmetic
   from inactive branches (e.g. squaring a large value during cmin). */
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

static const char *op_names[] = {
    "id", "add", "sub", "mul", "div", "pow", "mod",
    "avg", "std", "var", "min", "max", "med",
    "lag", "dif", "ret", "ewm", "ewv", "ews", "zsc",
    "neg", "inv", "abs", "sqrt", "log", "exp", "lnot",
    "expm1", "log1p", "sign", "inc", "dec",
    "greater", "greater_equal", "less", "less_equal",
    "not_equal", "equal", "coalesce", "div_last", "sub_last",
    "zero_first", "zero_to_na", "is_na", "rank", "percentile", "ntile",
    "cov", "cor", "sync"
};

typedef struct { double value; ptrdiff_t index; } PtRank;

const char *pt_op_name(PtOp op)
{
    return op >= 0 && op < PT_OP_COUNT ? op_names[op] : "unknown";
}

int pt_op_parse(const char *name)
{
    for (int i = 0; i < PT_OP_COUNT; ++i)
        if (!strcmp(name, op_names[i]))
            return i;
    return -1;
}

size_t pt_workspace_size(ptrdiff_t rows, ptrdiff_t columns)
{
    size_t row_size = 8 * sizeof(double) + 2 * sizeof(ptrdiff_t);
    size_t col_size = sizeof(PtRank) + 8 * sizeof(double) + 2 * sizeof(ptrdiff_t);
    if (rows < 0 || columns < 0 || (size_t)rows > (SIZE_MAX - 512) / row_size)
        return SIZE_MAX;
    size_t size = (size_t)rows * row_size + 512;
    if ((size_t)columns > (SIZE_MAX - size) / col_size)
        return SIZE_MAX;
    return size + (size_t)columns * col_size;
}

static void *workspace_take(PtWorkspace *workspace, ptrdiff_t n, size_t item_size)
{
    size_t start = (workspace->used + 15) & ~(size_t)15;
    if (start > workspace->size || n < 0
        || (size_t)n > (workspace->size - start) / item_size)
        return NULL;
    workspace->used = start + (size_t)n * item_size;
    return workspace->data + start;
}

static int compare_rank(const void *a, const void *b)
{
    const PtRank *x = a, *y = b;
    if (x->value < y->value) return -1;
    if (x->value > y->value) return 1;
    return (x->index > y->index) - (x->index < y->index);
}

static double modulo(double x, double y)
{
    double value = fmod(x, y);
    if (value != 0 && !isnan(value) && signbit(value) != signbit(y))
        value += y;
    return value == 0 ? copysign(0.0, y) : value;
}

static double binary(PtOp op, double x, double y)
{
    switch (op) {
        case PT_ADD: return x + y;
        case PT_SUB: return x - y;
        case PT_MUL: return x * y;
        case PT_DIV: return x / y;
        case PT_POW: return pow(x, y);
        case PT_MOD: return modulo(x, y);
        case PT_MIN: return x < y ? x : y;
        case PT_MAX: return x > y ? x : y;
        case PT_GREATER: return !isnan(x) && !isnan(y) && x > y;
        case PT_GREATER_EQUAL: return !isnan(x) && !isnan(y) && x >= y;
        case PT_LESS: return !isnan(x) && !isnan(y) && x < y;
        case PT_LESS_EQUAL: return !isnan(x) && !isnan(y) && x <= y;
        case PT_NOT_EQUAL: return isnan(x) || isnan(y) || x != y;
        case PT_EQUAL: return !isnan(x) && !isnan(y) && x == y;
        default: return NAN;
    }
}

static int contiguous_nonalias(PtColumn input, const char *destination, ptrdiff_t rows)
{
    if (input.indices || input.stride != sizeof(double)
        || ((uintptr_t)input.data | (uintptr_t)destination) % sizeof(double)) return 0;
    uintptr_t source = (uintptr_t)input.data, target = (uintptr_t)destination;
    uintptr_t size = (uintptr_t)rows * sizeof(double);
    return source + size <= target || target + size <= source;
}

static inline double contiguous_get(const char *source, ptrdiff_t row)
{
    double value;
    memcpy(&value, source + row * sizeof(double), sizeof(value));
    return value;
}

static int elementwise(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                       ptrdiff_t columns, PtArray out)
{
    for (ptrdiff_t c = 0; c < columns; ++c) {
        PtColumn x = inputs[c];
        char *destination = out.data + c * out.column_stride;
        int contiguous = !out.indices && out.row_stride == sizeof(double)
            && contiguous_nonalias(x, destination, rows);
#define PT_UNARY_LOOP(expression) \
        if (contiguous) { \
            const char *PT_RESTRICT source = x.data; \
            double *PT_RESTRICT target = (double *)destination; \
            for (ptrdiff_t r = 0; r < rows; ++r) { \
                double value = contiguous_get(source, r); \
                target[r] = (expression); \
            } \
        } else \
            for (ptrdiff_t r = 0; r < rows; ++r) { \
                double value = pt_get(x, r); \
                double result = (expression); \
                memcpy(destination + r * out.row_stride, &result, sizeof(result)); \
            }
        switch (k.op) {
            case PT_ID: PT_UNARY_LOOP(value); break;
            case PT_NEG: PT_UNARY_LOOP(-value); break;
            case PT_INV: PT_UNARY_LOOP(1.0 / value); break;
            case PT_ABS: PT_UNARY_LOOP(fabs(value)); break;
            case PT_SQRT: PT_UNARY_LOOP(sqrt(value)); break;
            case PT_LOG: PT_UNARY_LOOP(log(value)); break;
            case PT_EXP: PT_UNARY_LOOP(exp(value)); break;
            case PT_LNOT: PT_UNARY_LOOP(value == 0); break;
            case PT_EXPM1: PT_UNARY_LOOP(expm1(value)); break;
            case PT_LOG1P: PT_UNARY_LOOP(log1p(value)); break;
            case PT_SIGN: PT_UNARY_LOOP(isnan(value) ? NAN : (value > 0) - (value < 0)); break;
            case PT_INC: PT_UNARY_LOOP(value + 1); break;
            case PT_DEC: PT_UNARY_LOOP(value - 1); break;
            case PT_ZERO_FIRST: PT_UNARY_LOOP(r == 0 ? 0 : value); break;
            case PT_ZERO_TO_NA: PT_UNARY_LOOP(value == 0 ? NAN : value); break;
            case PT_IS_NA: PT_UNARY_LOOP(isnan(value)); break;
            default: return -1;
        }
#undef PT_UNARY_LOOP
    }
    return 0;
}

static int reduction_contiguous(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                                 ptrdiff_t columns, PtArray out, PtWorkspace workspace)
{
    if (!columns || out.indices || out.row_stride != sizeof(double)) return 0;
    if (k.op != PT_ADD && k.op != PT_SUB && k.op != PT_MUL
        && k.op != PT_DIV && k.op != PT_AVG && k.op != PT_COALESCE) return 0;
    for (ptrdiff_t c = 0; c < columns; ++c)
        if (!contiguous_nonalias(inputs[c], out.data, rows)) return 0;
    double *PT_RESTRICT target = (double *)out.data;
    if (k.op == PT_ADD || k.op == PT_AVG) {
        double *PT_RESTRICT counts = workspace_take(&workspace, rows, sizeof(double));
        if (!counts && rows) return 0;
        for (ptrdiff_t r = 0; r < rows; ++r) { target[r] = 0; counts[r] = 0; }
        for (ptrdiff_t c = 0; c < columns; ++c) {
            const char *PT_RESTRICT source = inputs[c].data;
            for (ptrdiff_t r = 0; r < rows; ++r) {
                double value = contiguous_get(source, r);
                int valid = !isnan(value);
                target[r] += valid ? value : 0;
                counts[r] += valid;
            }
        }
        if (k.op == PT_AVG)
            for (ptrdiff_t r = 0; r < rows; ++r) {
                int valid = k.ignore_nans ? counts[r] > 0 : counts[r] == (double)columns;
                target[r] = valid ? target[r] / counts[r] : NAN;
            }
        else
            for (ptrdiff_t r = 0; r < rows; ++r)
                if (!(k.ignore_nans ? counts[r] > 0 : counts[r] == (double)columns))
                    target[r] = NAN;
        return 1;
    }
    const char *first = inputs[0].data;
    for (ptrdiff_t r = 0; r < rows; ++r) target[r] = contiguous_get(first, r);
    for (ptrdiff_t c = 1; c < columns; ++c) {
        const char *PT_RESTRICT source = inputs[c].data;
        switch (k.op) {
        case PT_SUB:
            for (ptrdiff_t r = 0; r < rows; ++r) target[r] -= contiguous_get(source, r);
            break;
        case PT_MUL:
            for (ptrdiff_t r = 0; r < rows; ++r) target[r] *= contiguous_get(source, r);
            break;
        case PT_DIV:
            for (ptrdiff_t r = 0; r < rows; ++r) target[r] /= contiguous_get(source, r);
            break;
        case PT_COALESCE:
            for (ptrdiff_t r = 0; r < rows; ++r)
                if (isnan(target[r])) target[r] = contiguous_get(source, r);
            break;
        default: break;
        }
    }
    return 1;
}

static int reduction(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                     ptrdiff_t columns, PtArray out, PtWorkspace workspace)
{
    if (reduction_contiguous(k, inputs, rows, columns, out, workspace)) return 0;
    PtRank *sort = workspace_take(&workspace, columns, sizeof(*sort));
    if (!sort && columns)
        return -1;
    for (ptrdiff_t r = 0; r < rows; ++r) {
        ptrdiff_t count = 0;
        int missing = 0;
        double value = NAN, sum = 0;
        for (ptrdiff_t c = 0; c < columns; ++c) {
            double x = pt_get(inputs[c], r);
            if (isnan(x)) { missing = 1; continue; }
            if (!count) value = k.op == PT_ADD ? 0.0 + x : x;
            else if (k.op <= PT_MOD || k.op == PT_MIN || k.op == PT_MAX)
                value = binary(k.op, value, x);
            if (k.op == PT_MED)
                sort[count] = (PtRank){ x, c };
            if (k.op == PT_AVG || k.op == PT_VAR || k.op == PT_STD) sum += x;
            ++count;
        }
        if (k.op == PT_COALESCE) {
            for (ptrdiff_t c = 0; c < columns; ++c) {
                value = pt_get(inputs[c], r);
                if (!isnan(value)) break;
            }
        } else if (k.op >= PT_GREATER && k.op <= PT_EQUAL) {
            value = columns >= 2
                ? binary(k.op, pt_get(inputs[0], r), pt_get(inputs[1], r)) : NAN;
        } else if (k.op == PT_AVG) {
            value = count ? sum / (double)count : NAN;
        } else if (k.op == PT_VAR || k.op == PT_STD) {
            double mean = count ? sum / (double)count : NAN, m2 = 0;
            for (ptrdiff_t c = 0; c < columns; ++c) {
                double x = pt_get(inputs[c], r);
                if (!isnan(x)) m2 += (x - mean) * (x - mean);
            }
            value = count ? m2 / (double)count : NAN;
            if (k.op == PT_STD) value = sqrt(value);
        } else if (k.op == PT_MED && count) {
            qsort(sort, (size_t)count, sizeof(*sort), compare_rank);
            value = count % 2 ? sort[count / 2].value
                : (sort[count / 2 - 1].value + sort[count / 2].value) / 2;
        }
        int propagates_nan = k.op >= PT_SUB && k.op <= PT_MOD;
        if (k.op != PT_COALESCE
            && (!count || (missing && (!k.ignore_nans || propagates_nan))))
            value = NAN;
        pt_put(out, r, 0, value);
    }
    return 0;
}

static int cross_section(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                         ptrdiff_t columns, PtArray out, PtWorkspace workspace)
{
    PtRank *sort = workspace_take(&workspace, columns, sizeof(*sort));
    if (!sort && columns)
        return -1;
    int tied_rows = 0;
    for (ptrdiff_t r = 0; r < rows; ++r) {
        ptrdiff_t count = 0;
        for (ptrdiff_t c = 0; c < columns; ++c) {
            double value = pt_get(inputs[c], r);
            pt_put(out, r, c, NAN);
            if (!isnan(value)) sort[count++] = (PtRank){ value, c };
        }
        qsort(sort, (size_t)count, sizeof(*sort), compare_rank);
        for (ptrdiff_t i = 1; i < count; ++i)
            if (sort[i - 1].value == sort[i].value) { ++tied_rows; break; }
        for (ptrdiff_t rank = 0; rank < count; ++rank) {
            double value = (double)rank;
            if (k.op == PT_PERCENTILE)
                value = count > 1 ? value / (double)(count - 1) : 0;
            else if (k.op == PT_NTILE)
                value = floor(value * k.argument / (double)count) + 1;
            pt_put(out, r, sort[rank].index, value);
        }
    }
    return tied_rows;
}

static int scan(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                ptrdiff_t columns, PtArray out, PtWorkspace workspace)
{
    unsigned char *valid = workspace_take(&workspace, rows, sizeof(*valid));
    if (!valid && rows)
        return -1;
    memset(valid, 1, (size_t)rows);
    for (ptrdiff_t c = 0; c < columns; ++c)
        for (ptrdiff_t r = 0; r < rows; ++r)
            if (isnan(pt_get(inputs[c], r))) valid[r] = 0;
    for (ptrdiff_t c = 0; c < columns; ++c) {
        double accumulator = 0, squares = 0, first = NAN;
        ptrdiff_t count = 0;
        for (ptrdiff_t i = 0; i < rows; ++i) {
            ptrdiff_t r = k.ascending ? i : rows - i - 1;
            if (!valid[r]) { pt_put(out, r, c, NAN); continue; }
            double x = pt_get(inputs[c], r), value;
            if (!count) { accumulator = x; first = x; }
            else if (k.op == PT_ADD || k.op == PT_AVG || k.op == PT_VAR || k.op == PT_STD)
                accumulator += x;
            else if (k.op == PT_SUB || k.op == PT_MUL || k.op == PT_MIN || k.op == PT_MAX)
                accumulator = binary(k.op, accumulator, x);
            if (k.op == PT_VAR || k.op == PT_STD) squares += x * x;
            ++count;
            value = accumulator;
            switch (k.op) {
                case PT_AVG: value = accumulator / (double)count; break;
                case PT_VAR:
                case PT_STD:
                    value = count > 1
                        ? (squares - accumulator * accumulator / (double)count)
                          / (double)(count - 1) : NAN;
                    if (k.op == PT_STD) value = sqrt(value);
                    break;
                case PT_LAG: value = first; break;
                case PT_DIF: value = x - first; break;
                case PT_RET: value = first == 0 ? NAN : x / first - 1; break;
                case PT_ID:
                case PT_SYNC: value = x; break;
                default: break;
            }
            pt_put(out, r, c, value);
        }
    }
    return 0;
}

static void ewma(PtColumn input, ptrdiff_t rows, double alpha, double *out)
{
    if (!rows) return;
    double decay = 1 - alpha, first = pt_get(input, 0);
    double scale = pow(decay, (double)(rows - 1));
    int stable = scale > 1e-200 && isfinite(first);
    if (stable) {
        double minimum = DBL_MIN / (alpha * scale);
        for (ptrdiff_t r = 0; r < rows; ++r) {
            double magnitude = fabs(pt_get(input, r));
            if (isfinite(magnitude) && magnitude > 0 && magnitude < minimum) { stable = 0; break; }
        }
    }
    if (stable) {
        double mean = first;
        out[0] = first;
        for (ptrdiff_t r = 1; r < rows; ++r) {
            mean = decay * mean + alpha * pt_get(input, r);
            out[r] = mean;
        }
    } else {
        double sum = 0;
        for (ptrdiff_t r = 0; r < rows; ++r) {
            sum += pt_get(input, r) * (alpha * scale / pow(decay, (double)r));
            out[r] = sum / pow(decay, (double)(rows - r - 1))
                + first * pow(decay, (double)(r + 1));
        }
    }
}

static int rolling_ew(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                      ptrdiff_t columns, PtArray out, PtWorkspace workspace)
{
    double *mean = workspace_take(&workspace, rows, sizeof(double));
    double *variance = workspace_take(&workspace, rows, sizeof(double));
    double *bias = workspace_take(&workspace, rows, sizeof(double));
    if (rows && (!mean || !variance || !bias)) return -1;
    double alpha = 2.0 / ((double)k.window + 1);
    double weight = 1, sum = 0, squares = 0;
    for (ptrdiff_t r = 0; r < rows; ++r) {
        if (r < k.window) {
            sum += weight;
            squares += weight * weight;
            weight *= 1 - alpha;
        }
        double denominator = sum * sum - squares;
        bias[r] = denominator > 0 ? sum * sum / denominator : NAN;
    }
    for (ptrdiff_t c = 0; c < columns; ++c) {
        ewma(inputs[c], rows, alpha, mean);
        if (k.op == PT_EWV || k.op == PT_EWS) {
            for (ptrdiff_t r = 0; r < rows; ++r) {
                double delta = pt_get(inputs[c], r) - mean[r];
                variance[r] = delta * delta;
            }
            ewma((PtColumn){ (const char *)variance, sizeof(double) }, rows, alpha, mean);
        }
        for (ptrdiff_t r = 0; r < rows; ++r) {
            double value = mean[r];
            if (k.op == PT_EWV || k.op == PT_EWS) {
                if (k.argument != 0) value *= bias[r];
                if (k.op == PT_EWS) value = sqrt(value);
            }
            pt_put(out, r, c, value);
        }
    }
    return 0;
}

typedef struct {
    ptrdiff_t count;
    double sum, mean, m2;
} MovingState;

/* Preserve Bottleneck's update order, including near-zero variance drift.
   Copyright 2010-2019 Keith Goodman, 2019 Bottleneck Developers.
   Redistribution terms are in Bottleneck-LICENSE.txt. */
static void moving_update(MovingState *state, double x, double old, int initial, int moments)
{
    if (!isnan(x) && !isnan(old)) {
        double delta = x - old;
        state->sum += delta;
        if (moments) {
            double centered_old = old - state->mean;
            state->mean += delta * (1.0 / (double)state->count);
            state->m2 += ((x - state->mean) + centered_old) * delta;
        }
    } else if (!isnan(x)) {
        state->sum += x;
        ++state->count;
        if (moments) {
            double delta = x - state->mean;
            state->mean += initial ? delta / (double)state->count
                : delta * (1.0 / (double)state->count);
            state->m2 += delta * (x - state->mean);
        }
    } else if (!isnan(old)) {
        state->sum -= old;
        --state->count;
        if (moments) {
            if (state->count) {
                double delta = old - state->mean;
                state->mean -= delta * (1.0 / (double)state->count);
                state->m2 -= delta * (old - state->mean);
            } else { state->mean = 0; state->m2 = 0; }
        }
    }
}

static double moving_average(MovingState state, int initial)
{
    return initial ? state.sum / (double)state.count
        : state.sum * (1.0 / (double)state.count);
}

static double moving_variance(MovingState *state, ptrdiff_t ddof, int initial)
{
    if (state->m2 < 0) state->m2 = 0;
    return initial ? state->m2 / (double)(state->count - ddof)
        : state->m2 * (1.0 / (double)(state->count - ddof));
}

static int rolling(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                   ptrdiff_t columns, PtArray out, PtWorkspace workspace)
{
    if (k.window < 1) return -2;
    if (k.op == PT_EWM || k.op == PT_EWV || k.op == PT_EWS)
        return rolling_ew(k, inputs, rows, columns, out, workspace);
    if (k.op == PT_LAG || k.op == PT_DIF || k.op == PT_RET) {
        if (k.window < 2) return -2;
        for (ptrdiff_t c = 0; c < columns; ++c)
            for (ptrdiff_t r = 0; r < rows; ++r) {
                double value = NAN;
                if (r >= k.window - 1) {
                    value = pt_get(inputs[c], r - k.window + 1);
                    if (k.op == PT_DIF) value = pt_get(inputs[c], r) - value;
                    if (k.op == PT_RET) value = pt_get(inputs[c], r) / value - 1;
                }
                pt_put(out, r, c, value);
            }
        return 0;
    }
    if (k.op == PT_MED) {
        PtRank *sort = workspace_take(&workspace, columns, sizeof(*sort));
        if (!sort && columns) return -1;
        if (k.window > columns) return -2;
        int user_errors = fetestexcept(FE_ALL_EXCEPT);
        for (ptrdiff_t r = 0; r < rows; ++r)
            for (ptrdiff_t c = 0; c < columns; ++c) {
                ptrdiff_t count = 0;
                if (c >= k.window - 1)
                    for (ptrdiff_t j = c - k.window + 1; j <= c; ++j) {
                        double value = pt_get(inputs[j], r);
                        if (!isnan(value)) sort[count++] = (PtRank){ value, j };
                    }
                double value = NAN;
                if (count == k.window) {
                    qsort(sort, (size_t)count, sizeof(*sort), compare_rank);
                    value = count % 2 ? sort[count / 2].value
                        : (sort[count / 2 - 1].value + sort[count / 2].value) / 2;
                }
                pt_put(out, r, c, value);
            }
        feclearexcept(FE_ALL_EXCEPT);
        if (user_errors) feraiseexcept(user_errors);
        return 0;
    }
    ptrdiff_t *queue = workspace_take(&workspace, rows, sizeof(*queue));
    double *averages = k.op == PT_ZSC ? workspace_take(&workspace, rows, sizeof(double)) : NULL;
    double *stds = k.op == PT_ZSC ? workspace_take(&workspace, rows, sizeof(double)) : NULL;
    if (rows && (!queue || (k.op == PT_ZSC && (!averages || !stds)))) return -1;
    int user_errors = fetestexcept(FE_ALL_EXCEPT);
    for (ptrdiff_t c = 0; c < columns; ++c) {
        ptrdiff_t head = 0, tail = 0;
        MovingState state = {0};
        int moments = k.op == PT_VAR || k.op == PT_STD || k.op == PT_ZSC;
        for (ptrdiff_t r = 0; r < rows; ++r) {
            double x = pt_get(inputs[c], r);
            double old = r >= k.window ? pt_get(inputs[c], r - k.window) : NAN;
            moving_update(&state, x, old, r < k.window, moments);
            if (!isnan(x)) {
                if (k.op == PT_MIN || k.op == PT_MAX) {
                    while (tail > head) {
                        double previous = pt_get(inputs[c], queue[tail - 1]);
                        if (k.op == PT_MIN ? previous < x : previous > x) break;
                        --tail;
                    }
                    queue[tail++] = r;
                }
            }
            while (head < tail && queue[head] <= r - k.window) ++head;
            ptrdiff_t minimum = k.op == PT_AVG || k.op == PT_ZSC ? 2 : k.window;
            double value = NAN;
            if (state.count >= minimum) {
                double average = moving_average(state, r < k.window);
                double variance = moments ? moving_variance(&state, 0, r < k.window) : 0;
                switch (k.op) {
                    case PT_ADD: value = state.sum; break;
                    case PT_AVG: value = average; break;
                    case PT_VAR: value = variance; break;
                    case PT_STD: value = sqrt(variance); break;
                    case PT_ZSC: averages[r] = average; stds[r] = sqrt(variance); break;
                    case PT_MIN:
                    case PT_MAX: value = head < tail
                        ? pt_get(inputs[c], queue[head]) : NAN; break;
                    default: return -1;
                }
            }
            if (k.op == PT_ZSC) {
                if (state.count < minimum) averages[r] = stds[r] = NAN;
            } else pt_put(out, r, c, value);
        }
        feclearexcept(FE_ALL_EXCEPT);
        if (k.op == PT_ZSC) {
            for (ptrdiff_t r = 0; r < rows; ++r) {
                double delta = pt_get(inputs[c], r) - averages[r];
                pt_put(out, r, c, stds[r] != 0 ? delta / stds[r] : NAN);
            }
            user_errors |= fetestexcept(FE_ALL_EXCEPT);
        }
    }
    feclearexcept(FE_ALL_EXCEPT);
    if (user_errors) feraiseexcept(user_errors);
    return 0;
}

static int rolling_covariance(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                              ptrdiff_t columns, PtArray out, PtWorkspace workspace)
{
    if (k.window < 2) {
        for (ptrdiff_t r = 0; r < rows; ++r) pt_put(out, r, 0, NAN);
        return 0;
    }
    double *mean_products = workspace_take(&workspace, rows, sizeof(double));
    double *variance_products = workspace_take(&workspace, rows, sizeof(double));
    double *products = workspace_take(&workspace, rows, sizeof(double));
    double *means = workspace_take(&workspace, rows, sizeof(double));
    double *variances = workspace_take(&workspace, rows, sizeof(double));
    if (rows && (!mean_products || !variance_products || !products || !means || !variances))
        return -1;
    for (ptrdiff_t r = 0; r < rows; ++r)
        mean_products[r] = variance_products[r] = products[r] = 1;
    int user_errors = fetestexcept(FE_ALL_EXCEPT);
    for (ptrdiff_t c = 0; c < columns; ++c) {
        MovingState state = {0};
        for (ptrdiff_t r = 0; r < rows; ++r) {
            moving_update(&state, pt_get(inputs[c], r),
                r >= k.window ? pt_get(inputs[c], r - k.window) : NAN,
                r < k.window, k.op == PT_COR);
            means[r] = state.count >= k.window ? moving_average(state, r < k.window) : NAN;
            variances[r] = state.count >= k.window && k.op == PT_COR
                ? moving_variance(&state, 1, r < k.window) : NAN;
        }
        feclearexcept(FE_ALL_EXCEPT);
        for (ptrdiff_t r = 0; r < rows; ++r) {
            products[r] *= pt_get(inputs[c], r);
            mean_products[r] *= means[r];
            if (k.op == PT_COR) variance_products[r] *= variances[r];
        }
        user_errors |= fetestexcept(FE_ALL_EXCEPT);
    }
    MovingState state = {0};
    for (ptrdiff_t r = 0; r < rows; ++r) {
        moving_update(&state, products[r], r >= k.window ? products[r - k.window] : NAN,
            r < k.window, 0);
        means[r] = state.count >= k.window ? moving_average(state, r < k.window) : NAN;
    }
    feclearexcept(FE_ALL_EXCEPT);
    if (user_errors) feraiseexcept(user_errors);
    for (ptrdiff_t r = 0; r < rows; ++r) {
        double value = (means[r] - mean_products[r]) * (double)k.window
            / (double)(k.window - 1);
        if (k.op == PT_COR) {
            double denominator = sqrt(variance_products[r]);
            value = !isnan(denominator) && denominator > 0 ? value / denominator : NAN;
        }
        pt_put(out, r, 0, value);
    }
    return 0;
}

int pt_kernel_run(PtKernel k, const PtColumn *inputs, ptrdiff_t rows,
                  ptrdiff_t columns, PtArray out, PtWorkspace workspace)
{
    workspace.used = 0;
    if (k.mode == PT_REDUCTION) {
        int previous = fetestexcept(FE_ALL_EXCEPT);
        int result = reduction(k, inputs, rows, columns, out, workspace);
        if (k.op == PT_ADD || (k.op >= PT_AVG && k.op <= PT_MED)) {
            feclearexcept(FE_ALL_EXCEPT);
            if (previous) feraiseexcept(previous);
        }
        return result;
    }
    if (k.mode == PT_SCAN)
        return scan(k, inputs, rows, columns, out, workspace);
    if (k.mode == PT_ROLLING) {
        if (k.window < 1) return -2;
        if (k.op == PT_COV || k.op == PT_COR)
            return rolling_covariance(k, inputs, rows, columns, out, workspace);
        return rolling(k, inputs, rows, columns, out, workspace);
    }
    if (k.op == PT_RANK || k.op == PT_PERCENTILE || k.op == PT_NTILE)
        return cross_section(k, inputs, rows, columns, out, workspace);
    if (k.op == PT_DIV_LAST || k.op == PT_SUB_LAST) {
        if (columns < 2) return -2;
        for (ptrdiff_t c = 0; c < columns - 1; ++c)
            for (ptrdiff_t r = 0; r < rows; ++r) {
                double x = pt_get(inputs[c], r), y = pt_get(inputs[columns - 1], r);
                pt_put(out, r, c, k.op == PT_DIV_LAST ? x / y : x - y);
            }
        return 0;
    }
    return elementwise(k, inputs, rows, columns, out);
}
