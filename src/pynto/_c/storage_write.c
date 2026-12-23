#include "storage.h"
#include "storage_values.h"
#include <math.h>
#include <string.h>

typedef struct {
    PyObject *parts, *metadata, *data;
    Py_buffer input;
    PtStoredColumn saved;
    int type, width, little;
    int64_t start, stop, data_offset;
    Py_ssize_t first, last, stride, bytes, tail_bytes, tail_index;
} WriteColumn;

static int command_append(PyObject *commands, PyObject *command)
{
    if (!command) return -1;
    int result = PyList_Append(commands, command);
    Py_DECREF(command);
    return result;
}

static int record_parts(PyObject *record, PyObject **metadata, PyObject **packed)
{
    if (!PyTuple_Check(record) || PyTuple_GET_SIZE(record) != 2) {
        PyErr_SetString(PyExc_TypeError, "Expected (metadata, packed record)");
        return -1;
    }
    *metadata = PyTuple_GET_ITEM(record, 0); *packed = PyTuple_GET_ITEM(record, 1);
    return 0;
}

static int record_delete(PyObject *commands, PyObject *remove, PyObject *record)
{
    PyObject *metadata, *packed;
    if (record_parts(record, &metadata, &packed) < 0) return -1;
    PtStoredColumn column;
    if (pt_stored_column(metadata, &column) < 0) return -1;
    int result = command_append(commands, Py_BuildValue("(sO)", "DEL", column.key));
    Py_DECREF(column.key);
    return result < 0 ? -1 : PyList_Append(remove, packed);
}

PyObject *pt_delete_columns(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *store_arg, *records_arg;
    if (!PyArg_ParseTuple(args, "OO:delete_columns", &store_arg, &records_arg)) return NULL;
    PtStore *store = pt_store_check(store_arg);
    if (!store) return NULL;
    PyObject *records = PySequence_Tuple(records_arg);
    PyObject *commands = PyList_New(0), *remove = Py_BuildValue("[ss]", "ZREM", "p2m");
    PyObject *result = NULL;
    if (!records || !commands || !remove) goto done;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(records); ++i)
        if (record_delete(commands, remove, PySequence_Fast_GET_ITEM(records, i)) < 0)
            goto done;
    if (PyList_GET_SIZE(remove) > 2 && PyList_Append(commands, remove) < 0) goto done;
    PyObject *reply = pt_store_run(store, commands, 1, 0);
    if (reply) { Py_DECREF(reply); result = Py_NewRef(Py_None); }
done:
    Py_XDECREF(records); Py_XDECREF(commands); Py_XDECREF(remove);
    return result;
}

static PyObject *header_key(PyObject *metadata)
{
    PyObject *col = PyObject_GetAttrString(metadata, "col_header");
    PyObject *row = PyObject_GetAttrString(metadata, "row_header");
    PyObject *key = col && row ? PyTuple_Pack(2, col, row) : NULL;
    Py_XDECREF(col); Py_XDECREF(row);
    return key;
}

static int input_buffer(WriteColumn *column, PyObject *array)
{
    if (PyObject_GetBuffer(array, &column->input, PyBUF_FORMAT | PyBUF_STRIDES) < 0) return -1;
    Py_buffer *view = &column->input;
    if (view->ndim != 1 || view->suboffsets || !view->format
        || view->itemsize != column->width || !view->shape || view->shape[0] < 0) {
        PyErr_SetString(PyExc_TypeError, "Expected a one-dimensional typed series buffer");
        return -1;
    }
    const char *format = view->format;
    column->little = pt_storage_little_endian();
    if (strchr("@=<>!|", format[0]) && format[0]) {
        if (*format == '<') column->little = 1;
        else if (*format == '>' || *format == '!') column->little = 0;
        ++format;
    }
    if (strlen(format) != 1
        || (column->type == 'F' && *format != 'd')
        || (column->type == 'N' && !strchr("ilqn", *format))
        || (column->type == 'B' && *format != '?')) {
        PyErr_SetString(PyExc_TypeError, "Series buffer format does not match stored datatype");
        return -1;
    }
    uint64_t length = (uint64_t)column->stop - (uint64_t)column->start;
    if (column->stop < column->start || length != (uint64_t)view->shape[0]) {
        PyErr_SetString(PyExc_ValueError, "Series index must be contiguous and match its data length");
        return -1;
    }
    Py_ssize_t bytes;
    if (pt_size_product(view->shape[0], column->width, &bytes) < 0) return -1;
    if (bytes != view->len) {
        PyErr_SetString(PyExc_ValueError, "Series buffer has an inconsistent byte length");
        return -1;
    }
    column->first = 0; column->last = view->shape[0];
    column->stride = view->strides ? view->strides[0] : view->itemsize;
    return 0;
}

static double input_float(WriteColumn *column, Py_ssize_t row)
{
    const unsigned char *data = (const unsigned char *)column->input.buf + row * column->stride;
    if (column->little) return pt_storage_f64(data);
    unsigned char reversed[8];
    for (int i = 0; i < 8; ++i) reversed[i] = data[7 - i];
    return pt_storage_f64(reversed);
}

static int trim_input(WriteColumn *column)
{
    Py_ssize_t first = 0, last = column->last;
    Py_BEGIN_ALLOW_THREADS
    while (first < last && isnan(input_float(column, first))) ++first;
    while (last > first && isnan(input_float(column, last - 1))) --last;
    Py_END_ALLOW_THREADS
    if (first < last) {
        column->start += first; column->stop -= column->last - last;
        column->first = first; column->last = last;
    }
    return 0;
}

static PyObject *serialise(WriteColumn *column, PtStore *store)
{
    Py_ssize_t length = column->last - column->first;
    if (pt_size_product(length, column->width, &column->bytes) < 0) return NULL;
    const unsigned char *source = column->input.buf ? column->input.buf : (const unsigned char *)"";
    if (column->first) source += column->first * column->stride;
    if (column->stride == column->width && (column->little || column->width == 1))
        return PyMemoryView_FromMemory((char *)source, column->bytes, PyBUF_READ);
    PyObject *owner = pt_buffer_new(column->bytes);
    if (!owner) return NULL;
    unsigned char *target = ((PtBuffer *)owner)->data;
    Py_ssize_t stride = column->stride;
    int width = column->width, reverse = width == 8 && !column->little;
    Py_BEGIN_ALLOW_THREADS
    if (width == 1) {
        for (Py_ssize_t i = 0; i < length; ++i) target[i] = source[i * stride];
    } else if (reverse) {
        for (Py_ssize_t i = 0; i < length; ++i)
            for (int j = 0; j < 8; ++j) target[i * 8 + j] = source[i * stride + 7 - j];
    } else {
        for (Py_ssize_t i = 0; i < length; ++i)
            memcpy(target + i * 8, source + i * stride, 8);
    }
    Py_END_ALLOW_THREADS
    store->write_copy_bytes += (unsigned long long)column->bytes;
    return owner;
}

static int set_range(PyObject *metadata, int64_t start, int64_t stop)
{
    PyObject *first = PyLong_FromLongLong(start), *last = PyLong_FromLongLong(stop);
    int result = first && last && PyObject_SetAttrString(metadata, "start", first) == 0
        && PyObject_SetAttrString(metadata, "stop", last) == 0 ? 0 : -1;
    Py_XDECREF(first); Py_XDECREF(last);
    return result;
}

static PyObject *new_metadata(PyObject *factory, PyObject *frame, WriteColumn *column,
                              PyObject *period, PyObject *type, Py_ssize_t ordinal)
{
    return PyObject_CallFunction(factory, "LLOOOnOO", (long long)column->start,
        (long long)column->stop, period, type, frame, ordinal,
        PySequence_Fast_GET_ITEM(column->parts, 0),
        PySequence_Fast_GET_ITEM(column->parts, 1));
}

static int check_existing(PyObject *metadata, PyObject *period, PyObject *type)
{
    PyObject *old_period = PyObject_GetAttrString(metadata, "periodicity");
    PyObject *old_type = PyObject_GetAttrString(metadata, "type_");
    int periods = old_period ? PyObject_RichCompareBool(old_period, period, Py_EQ) : -1;
    int types = old_type ? PyObject_RichCompareBool(old_type, type, Py_EQ) : -1;
    Py_XDECREF(old_period); Py_XDECREF(old_type);
    if (periods < 0 || types < 0) return -1;
    if (!periods || !types) {
        PyErr_SetString(PyExc_AssertionError, !periods
            ? "Periodicity does not match saved data" : "Datatype does not match saved data");
        return -1;
    }
    return 0;
}

PyObject *pt_write_columns(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *store_arg, *frame, *series_arg, *records_arg, *factory;
    int overwrite;
    if (!PyArg_ParseTuple(args, "OOOOpO:write_columns", &store_arg, &frame,
                            &series_arg, &records_arg, &overwrite, &factory)) return NULL;
    PtStore *store = pt_store_check(store_arg);
    if (!store) return NULL;
    if (!PyUnicode_Check(frame)) {
        PyErr_SetString(PyExc_TypeError, "A frame name must be a string"); return NULL;
    }
    PyObject *series = PySequence_Tuple(series_arg);
    PyObject *records = PySequence_Tuple(records_arg);
    PyObject *commands = PyList_New(0), *saved = PyDict_New(), *seen = PySet_New(NULL);
    PyObject *remove = Py_BuildValue("[ss]", "ZREM", "p2m");
    PyObject *add = Py_BuildValue("[ss]", "ZADD", "p2m");
    PyObject *zero = PyLong_FromLong(0), *tails = NULL, *result = NULL;
    WriteColumn *columns = NULL;
    PtStoreRead *reads = NULL;
    Py_ssize_t count = series ? PySequence_Fast_GET_SIZE(series) : 0, tail_count = 0;
    if (!series || !records || !commands || !saved || !seen || !remove || !add || !zero)
        goto done;
    columns = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*columns));
    reads = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*reads));
    if (!columns || !reads) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(records); ++i) {
        PyObject *record = PySequence_Fast_GET_ITEM(records, i), *metadata, *packed;
        if (record_parts(record, &metadata, &packed) < 0) goto done;
        if (overwrite) {
            if (record_delete(commands, remove, record) < 0) goto done;
        } else {
            PyObject *key = header_key(metadata);
            int failed = !key || PyDict_SetItem(saved, key, record) < 0;
            Py_XDECREF(key);
            if (failed) goto done;
        }
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        WriteColumn *column = &columns[i];
        column->parts = PySequence_Tuple(PySequence_Fast_GET_ITEM(series, i));
        if (!column->parts) goto done;
        if (PySequence_Fast_GET_SIZE(column->parts) != 5) {
            PyErr_SetString(PyExc_ValueError, "A normalized series requires five fields");
            goto done;
        }
        PyObject *col = PySequence_Fast_GET_ITEM(column->parts, 0);
        PyObject *row = PySequence_Fast_GET_ITEM(column->parts, 1);
        PyObject *range = PySequence_Fast_GET_ITEM(column->parts, 2);
        PyObject *type = PySequence_Fast_GET_ITEM(column->parts, 3);
        PyObject *array = PySequence_Fast_GET_ITEM(column->parts, 4);
        if (!PyUnicode_Check(col) || !PyUnicode_Check(row)) {
            PyErr_SetString(PyExc_TypeError, "Series headers must be strings"); goto done;
        }
        PyObject *key = PyTuple_Pack(2, col, row);
        if (!key) goto done;
        int duplicate = PySet_Contains(seen, key);
        if (duplicate < 0 || PySet_Add(seen, key) < 0) { Py_DECREF(key); goto done; }
        if (duplicate) {
            Py_DECREF(key); PyErr_SetString(PyExc_ValueError, "Duplicate series headers"); goto done;
        }
        PyObject *record = PyDict_GetItemWithError(saved, key);
        if (!record && PyErr_Occurred()) { Py_DECREF(key); goto done; }
        column->type = pt_storage_typecode(type);
        column->width = column->type == 'B' ? 1 : 8;
        if (column->type < 0
            || pt_storage_integer_attr(range, "start", &column->start) < 0
            || pt_storage_integer_attr(range, "stop", &column->stop) < 0) {
            Py_DECREF(key); goto done;
        }
        if (column->start < INT32_MIN || column->start > INT32_MAX
            || column->stop < INT32_MIN || column->stop > INT32_MAX) {
            Py_DECREF(key);
            PyErr_SetString(PyExc_OverflowError, "Series ordinals exceed the stored 32-bit range");
            goto done;
        }
        if (input_buffer(column, array) < 0) { Py_DECREF(key); goto done; }
        if (!record && column->type == 'F') trim_input(column);
        PyObject *period = PyObject_GetAttrString(range, "periodicity");
        if (!period) { Py_DECREF(key); goto done; }
        if (!record) {
            column->metadata = new_metadata(factory, frame, column, period, type, PyDict_Size(saved));
            if (column->metadata) {
                PyObject *pair = PyTuple_Pack(2, column->metadata, Py_None);
                int failed = !pair || PyDict_SetItem(saved, key, pair) < 0;
                Py_XDECREF(pair);
                if (failed) Py_CLEAR(column->metadata);
            }
        } else {
            PyObject *metadata, *packed;
            if (record_parts(record, &metadata, &packed) < 0
                || check_existing(metadata, period, type) < 0) {
                Py_DECREF(period); Py_DECREF(key); goto done;
            }
            column->metadata = Py_NewRef(metadata);
            if (PyList_Append(remove, packed) < 0) {
                Py_DECREF(period); Py_DECREF(key); goto done;
            }
        }
        Py_DECREF(period); Py_DECREF(key);
        if (!column->metadata || pt_stored_column(column->metadata, &column->saved) < 0)
            goto done;
        if (column->saved.start < INT32_MIN || column->saved.start > INT32_MAX
            || column->saved.stop < INT32_MIN || column->saved.stop > INT32_MAX) {
            PyErr_SetString(PyExc_OverflowError, "Saved ordinals exceed the stored 32-bit range");
            goto done;
        }
        if (record) {
            if (column->start > column->saved.stop || column->stop < column->saved.start) {
                PyErr_SetString(PyExc_AssertionError, "Data is not contiguous with saved data");
                goto done;
            }
            if (column->start < column->saved.start) {
                if (column->stop < column->saved.stop) {
                    if (pt_size_product((Py_ssize_t)(column->saved.stop - column->stop),
                                        column->width, &column->tail_bytes) < 0) goto done;
                    int64_t begin = (column->stop - column->saved.start) * column->width;
                    column->tail_index = tail_count;
                    reads[tail_count++] = (PtStoreRead){
                        PyBytes_AS_STRING(column->saved.key),
                        (size_t)PyBytes_GET_SIZE(column->saved.key),
                        begin, begin + column->tail_bytes - 1
                    };
                }
            } else column->data_offset = (column->start - column->saved.start) * column->width;
            int64_t start = column->start < column->saved.start ? column->start : column->saved.start;
            int64_t stop = column->stop > column->saved.stop ? column->stop : column->saved.stop;
            if (set_range(column->metadata, start, stop) < 0) goto done;
        }
        column->data = serialise(column, store);
        if (!column->data) goto done;
        if (command_append(commands, Py_BuildValue("(sOLO)", "SETRANGE", column->saved.key,
                            (long long)column->data_offset, column->data)) < 0) goto done;
        PyObject *packed = PyObject_CallMethod(column->metadata, "pack", NULL);
        if (!packed) goto done;
        int failed = PyList_Append(add, zero) < 0 || PyList_Append(add, packed) < 0;
        Py_DECREF(packed);
        if (failed) goto done;
    }
    tails = pt_store_reads(store, reads, tail_count);
    if (!tails) goto done;
    if (!PyList_Check(tails) || PyList_GET_SIZE(tails) != tail_count) {
        PyErr_SetString(PyExc_ValueError, "Database prepend response count mismatch"); goto done;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        WriteColumn *column = &columns[i];
        if (!column->tail_bytes) continue;
        PyObject *tail = PyList_GET_ITEM(tails, column->tail_index);
        Py_buffer view;
        if (PyObject_GetBuffer(tail, &view, PyBUF_SIMPLE) < 0) goto done;
        Py_ssize_t length = view.len;
        PyBuffer_Release(&view);
        if (length != column->tail_bytes) {
            PyErr_SetString(PyExc_ValueError, "Truncated or corrupt saved column during prepend");
            goto done;
        }
        if (command_append(commands, Py_BuildValue("(sOnO)", "SETRANGE",
                            column->saved.key, column->bytes, tail)) < 0) goto done;
    }
    if ((PyList_GET_SIZE(remove) > 2 && PyList_Append(commands, remove) < 0)
        || (PyList_GET_SIZE(add) > 2 && PyList_Append(commands, add) < 0)) goto done;
    // Input buffers stay acquired until all borrowed command slices have been sent.
    PyObject *reply = pt_store_run(store, commands, 1, 0);
    if (reply) { Py_DECREF(reply); result = Py_NewRef(Py_None); }
done:
    Py_XDECREF(commands); Py_XDECREF(tails);
    if (columns)
        for (Py_ssize_t i = 0; i < count; ++i) {
            Py_XDECREF(columns[i].parts); Py_XDECREF(columns[i].metadata);
            Py_XDECREF(columns[i].data); Py_XDECREF(columns[i].saved.key);
            if (columns[i].input.obj) PyBuffer_Release(&columns[i].input);
        }
    PyMem_Free(columns); PyMem_Free(reads);
    Py_XDECREF(series); Py_XDECREF(records); Py_XDECREF(saved);
    Py_XDECREF(seen); Py_XDECREF(remove); Py_XDECREF(add); Py_XDECREF(zero);
    return result;
}
