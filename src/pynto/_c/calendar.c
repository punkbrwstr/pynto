#include "calendar.h"
#include <limits.h>

int64_t pt_floor_div(int64_t numerator, int64_t denominator)
{
    int64_t quotient = numerator / denominator;
    return quotient - (numerator % denominator < 0);
}

static int leap(int year)
{
    return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
}

int64_t pt_date_ordinal(int year, int month, int day)
{
    static const int before[] = {0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
    int64_t previous = (int64_t)year - 1;
    return previous * 365 + previous / 4 - previous / 100 + previous / 400
        + before[month] + (month > 2 && leap(year)) + day;
}

int pt_date_parts(int64_t ordinal, int *year, int *month, int *day)
{
    if (ordinal < 1 || ordinal > 3652059) return -1;
    int64_t remaining = ordinal - 1;
    int centuries400 = (int)(remaining / 146097);
    remaining %= 146097;
    int centuries = (int)(remaining / 36524);
    if (centuries == 4) centuries = 3;
    remaining -= (int64_t)centuries * 36524;
    int quadrennia = (int)(remaining / 1461);
    remaining %= 1461;
    int years = (int)(remaining / 365);
    if (years == 4) years = 3;
    remaining -= (int64_t)years * 365;
    *year = centuries400 * 400 + centuries * 100 + quadrennia * 4 + years + 1;
    static const int lengths[] = {0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    *month = 1;
    while (remaining >= lengths[*month] + (*month == 2 && leap(*year))) {
        remaining -= lengths[*month] + (*month == 2 && leap(*year));
        ++*month;
    }
    *day = (int)remaining + 1;
    return 0;
}

static int64_t month_end(int year, int month)
{
    static const int lengths[] = {0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int64_t day = pt_date_ordinal(year, month, lengths[month] + (month == 2 && leap(year)));
    int weekday = (int)((day - 1) % 7);
    return day - (weekday > 4 ? weekday - 4 : 0);
}

int pt_period_end(int periodicity, int64_t ordinal, int64_t *day)
{
    if (ordinal < -4000000 || ordinal > 4000000) return -1;
    if (periodicity == 'B')
        *day = 719163 + ordinal + 2 * pt_floor_div(ordinal + 3, 5);
    else if (periodicity == 'N') *day = 719160 + ordinal * 7;
    else if (periodicity == 'T') *day = 719161 + ordinal * 7;
    else if (periodicity == 'W') *day = 719162 + ordinal * 7;
    else if (periodicity == 'H') *day = 718798 + ordinal * 7;
    else if (periodicity == 'F') *day = 719164 + ordinal * 7;
    else {
        int64_t month = 1970 * 12 + (periodicity == 'M' ? ordinal
            : periodicity == 'Q' ? 2 + ordinal * 3
            : periodicity == 'Y' ? 11 + ordinal * 12 : INT64_MIN);
        if (month < 12 || month >= 10000 * 12) return -1;
        int year = (int)(month / 12);
        *day = month_end(year, (int)(month % 12) + 1);
    }
    return *day >= 1 && *day <= 3652059 ? 0 : -1;
}

int pt_period_ordinal(int periodicity, int64_t day, int64_t *ordinal)
{
    if (day < 1 || day > 3652059) return -1;
    int weekday = (int)((day - 1) % 7);
    if (periodicity == 'B') {
        if (weekday > 4) day += 7 - weekday;
        *ordinal = pt_floor_div(day - 1, 7) * 5 + (day - 1) % 7 - 513688;
        return 0;
    }
    int target, epoch;
    switch (periodicity) {
    case 'N': target = 0; epoch = 719160; break;
    case 'T': target = 1; epoch = 719161; break;
    case 'W': target = 2; epoch = 719162; break;
    case 'H': target = 3; epoch = 718798; break;
    case 'F': target = 4; epoch = 719164; break;
    default: {
        int year, month, date;
        if (pt_date_parts(day, &year, &month, &date) < 0) return -1;
        if (periodicity == 'M') *ordinal = (year - 1970) * 12 + month - 1;
        else if (periodicity == 'Q') *ordinal = (year - 1970) * 4 + (month - 1) / 3;
        else if (periodicity == 'Y') *ordinal = year - 1970;
        else return -1;
        return 0;
    }
    }
    int forward = target - weekday;
    if (forward < 0) forward += 7;
    *ordinal = pt_floor_div(day + forward - epoch, 7);
    return 0;
}

int pt_range_change(PtRange source, int periodicity, PtRange *destination)
{
    int64_t first, last, start, stop;
    if (pt_period_end(source.periodicity, source.start - 1, &first) < 0
        || pt_period_end(source.periodicity, source.stop - 1, &last) < 0
        || pt_period_ordinal(periodicity, first + 1, &start) < 0
        || pt_period_ordinal(periodicity, last, &stop) < 0) return -1;
    *destination = (PtRange){start, stop + 1, periodicity};
    return 0;
}

int pt_period_frequency(int periodicity)
{
    switch (periodicity) {
    case 'B': return 260;
    case 'N': case 'T': case 'W': case 'H': case 'F': return 52;
    case 'M': return 12;
    case 'Q': return 4;
    case 'Y': return 1;
    default: return 0;
    }
}

double pt_actual_actual(int64_t start, int64_t stop)
{
    if (start > stop) return -pt_actual_actual(stop, start);
    double total = 0;
    int year, month, day;
    if (pt_date_parts(start, &year, &month, &day) < 0) return 0;
    while (start < stop) {
        int64_t next = pt_date_ordinal(year + 1, 1, 1);
        if (next > stop) next = stop;
        total += (double)(next - start) / (leap(year) ? 366 : 365);
        start = next;
        ++year;
    }
    return total;
}
