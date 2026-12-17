#ifndef PYNTO_CALENDAR_H
#define PYNTO_CALENDAR_H

#include <stdint.h>

typedef struct {
    int64_t start, stop;
    int periodicity;
} PtRange;

int64_t pt_floor_div(int64_t numerator, int64_t denominator);
int64_t pt_date_ordinal(int year, int month, int day);
int pt_date_parts(int64_t ordinal, int *year, int *month, int *day);
int pt_period_end(int periodicity, int64_t ordinal, int64_t *day);
int pt_period_ordinal(int periodicity, int64_t day, int64_t *ordinal);
int pt_range_change(PtRange source, int periodicity, PtRange *destination);
int pt_period_frequency(int periodicity);
double pt_actual_actual(int64_t start, int64_t stop);

#endif
