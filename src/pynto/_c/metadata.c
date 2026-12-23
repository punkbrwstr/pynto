#include "storage.h"
#include <stdlib.h>
#include <string.h>

static uint32_t read32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void write32(unsigned char *p, uint32_t value)
{
    for (unsigned i = 0; i < 4; ++i) p[i] = (unsigned char)(value >> (i * 8));
}

static double read_double(const unsigned char *p)
{
    uint64_t bits = 0;
    for (unsigned i = 0; i < 8; ++i) bits |= (uint64_t)p[i] << (i * 8);
    double value;
    memcpy(&value, &bits, 8);
    return value;
}

static void write_double(unsigned char *p, double value)
{
    uint64_t bits;
    memcpy(&bits, &value, 8);
    for (unsigned i = 0; i < 8; ++i) p[i] = (unsigned char)(bits >> (i * 8));
}

static PyObject *fixed_string(const unsigned char *data, Py_ssize_t size)
{
    while (size && !data[size - 1]) --size;
    while (size && !data[0]) { ++data; --size; }
    return PyUnicode_DecodeUTF8((const char *)data, size, "strict");
}

static PyObject *decode_metadata(const unsigned char *data, Py_ssize_t size)
{
    if (size != 270 && size != 558) {
        PyErr_Format(PyExc_ValueError, "Unsupported metadata size: %zd bytes", size);
        return NULL;
    }
    Py_ssize_t key = size == 270 ? 96 : 256, header = size == 270 ? 64 : 128;
    Py_ssize_t base = key + header * 2;
    uint32_t start_bits = read32(data + base + 4), stop_bits = read32(data + base + 8);
    int32_t start, stop;
    memcpy(&start, &start_bits, 4); memcpy(&stop, &stop_bits, 4);
    PyObject *result = PyTuple_New(11);
    if (!result) return NULL;
    PyTuple_SET_ITEM(result, 0, fixed_string(data, key));
    PyTuple_SET_ITEM(result, 1, fixed_string(data + key, header));
    PyTuple_SET_ITEM(result, 2, fixed_string(data + key + header, header));
    PyTuple_SET_ITEM(result, 3, PyLong_FromUnsignedLong(read32(data + base)));
    PyTuple_SET_ITEM(result, 4, PyLong_FromLong(start));
    PyTuple_SET_ITEM(result, 5, PyLong_FromLong(stop));
    PyTuple_SET_ITEM(result, 6, PyUnicode_DecodeUTF8((const char *)data + base + 12, 1, "strict"));
    PyTuple_SET_ITEM(result, 7, PyUnicode_DecodeUTF8((const char *)data + base + 13, 1, "strict"));
    PyTuple_SET_ITEM(result, 8, PyFloat_FromDouble(read_double(data + base + 14)));
    PyTuple_SET_ITEM(result, 9, PyFloat_FromDouble(read_double(data + base + 22)));
    PyTuple_SET_ITEM(result, 10, PyBytes_FromStringAndSize((const char *)data + base + 30, 16));
    for (int i = 0; i < 11; ++i)
        if (!PyTuple_GET_ITEM(result, i)) { Py_DECREF(result); return NULL; }
    return result;
}

static PyObject *metadata_unpack(PyObject *module, PyObject *value)
{
    (void)module;
    Py_buffer buffer;
    if (PyObject_GetBuffer(value, &buffer, PyBUF_SIMPLE) < 0) return NULL;
    PyObject *result = decode_metadata(buffer.buf, buffer.len);
    PyBuffer_Release(&buffer);
    return result;
}

static int pack_string(unsigned char *out, PyObject *value, Py_ssize_t width, const char *name)
{
    Py_ssize_t length;
    const char *text = PyUnicode_AsUTF8AndSize(value, &length);
    if (!text) return -1;
    if (length > width) {
        PyErr_Format(PyExc_ValueError, "Metadata %s is too long: %zd bytes > %zd", name, length, width);
        return -1;
    }
    memcpy(out, text, (size_t)length);
    return 0;
}

static PyObject *metadata_pack(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *key, *col, *row, *ordinal, *start, *stop, *per, *type, *created, *updated, *id;
    if (!PyArg_UnpackTuple(args, "metadata_pack", 11, 11, &key, &col, &row, &ordinal,
                            &start, &stop, &per, &type, &created, &updated, &id)) return NULL;
    unsigned long long number = PyLong_AsUnsignedLongLong(ordinal);
    long long first = PyLong_AsLongLong(start), last = PyLong_AsLongLong(stop);
    double create = PyFloat_AsDouble(created), update = PyFloat_AsDouble(updated);
    if (PyErr_Occurred()) return NULL;
    if (number > UINT32_MAX || first < INT32_MIN || first > INT32_MAX
        || last < INT32_MIN || last > INT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Metadata integer exceeds the fixed storage width");
        return NULL;
    }
    Py_ssize_t per_size, type_size;
    const char *period = PyUnicode_AsUTF8AndSize(per, &per_size);
    const char *kind = PyUnicode_AsUTF8AndSize(type, &type_size);
    if (!period || !kind) return NULL;
    if (per_size != 1 || type_size != 1) {
        PyErr_SetString(PyExc_ValueError, "Metadata codes must be single-byte characters");
        return NULL;
    }
    Py_buffer identifier;
    if (PyObject_GetBuffer(id, &identifier, PyBUF_SIMPLE) < 0) return NULL;
    if (identifier.len != 16) {
        PyBuffer_Release(&identifier);
        PyErr_SetString(PyExc_ValueError, "Metadata UUID must contain exactly 16 bytes");
        return NULL;
    }
    PyObject *result = PyBytes_FromStringAndSize(NULL, 270);
    if (result) {
        unsigned char *out = (unsigned char *)PyBytes_AS_STRING(result);
        memset(out, 0, 270);
        if (pack_string(out, key, 96, "key") < 0
            || pack_string(out + 96, col, 64, "col_header") < 0
            || pack_string(out + 160, row, 64, "row_header") < 0) Py_CLEAR(result);
        else {
            write32(out + 224, (uint32_t)number);
            write32(out + 228, (uint32_t)first); write32(out + 232, (uint32_t)last);
            out[236] = (unsigned char)period[0]; out[237] = (unsigned char)kind[0];
            write_double(out + 238, create); write_double(out + 246, update);
            memcpy(out + 254, identifier.buf, 16);
        }
    }
    PyBuffer_Release(&identifier);
    return result;
}

static PyObject *query_prefix(const char *text, Py_ssize_t length, int legacy)
{
    Py_ssize_t key_width = legacy ? 256 : 96, header_width = legacy ? 128 : 64;
    const char *hash = memchr(text, '#', (size_t)length);
    Py_ssize_t key_size = hash ? hash - text : length;
    const char *col = hash ? hash + 1 : NULL;
    Py_ssize_t col_size = hash ? length - key_size - 1 : 0;
    const char *dollar = col ? memchr(col, '$', (size_t)col_size) : NULL;
    const char *row = dollar ? dollar + 1 : NULL;
    Py_ssize_t row_size = dollar ? text + length - row : 0;
    if (dollar) col_size = dollar - col;
    if (!key_size) {
        PyErr_SetString(PyExc_AssertionError, "A database key requires a frame name");
        return NULL;
    }
    int col_prefix = col_size && col[col_size - 1] == '*';
    int row_prefix = row_size && row[row_size - 1] == '*';
    Py_ssize_t col_length = col_size - col_prefix, row_length = row_size - row_prefix;
    if (key_size > key_width || (col_size && col_length > header_width)
        || (col_size && !col_prefix && row_length > header_width)) Py_RETURN_NONE;
    Py_ssize_t size = key_width;
    if (col_size) size += col_prefix ? col_length : header_width;
    if (col_size && !col_prefix && row_size) size += row_prefix ? row_length : header_width;
    PyObject *result = PyBytes_FromStringAndSize(NULL, size);
    if (!result) return NULL;
    char *data = PyBytes_AS_STRING(result);
    memset(data, 0, (size_t)size); memcpy(data, text, (size_t)key_size);
    if (col_size) memcpy(data + key_width, col, (size_t)col_length);
    if (col_size && !col_prefix && row_size)
        memcpy(data + key_width + header_width, row, (size_t)row_length);
    return result;
}

static int is_prefix(PyObject *shorter, PyObject *longer)
{
    Py_ssize_t size = PyBytes_GET_SIZE(shorter);
    return size <= PyBytes_GET_SIZE(longer)
        && !memcmp(PyBytes_AS_STRING(shorter), PyBytes_AS_STRING(longer), (size_t)size);
}

static PyObject *metadata_queries(PyObject *module, PyObject *value)
{
    (void)module;
    PyObject *keys = PySequence_Fast(value, "Metadata keys must be a sequence");
    if (!keys) return NULL;
    PyObject *requests = PyList_New(PySequence_Fast_GET_SIZE(keys));
    PyObject *unique = PyDict_New(), *prefixes = NULL, *result = NULL;
    if (!requests || !unique) goto done;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(keys); ++i) {
        PyObject *key = PySequence_Fast_GET_ITEM(keys, i);
        Py_ssize_t length;
        const char *text = PyUnicode_AsUTF8AndSize(key, &length);
        if (!text) goto done;
        PyObject *request = PyTuple_New(2);
        if (!request) goto done;
        PyList_SET_ITEM(requests, i, request);
        for (int layout = 0; layout < 2; ++layout) {
            PyObject *prefix = query_prefix(text, length, layout);
            if (!prefix) goto done;
            PyTuple_SET_ITEM(request, layout, prefix);
            if (prefix != Py_None && PyDict_SetItem(unique, prefix, Py_None) < 0) goto done;
        }
        if (PyTuple_GET_ITEM(request, 0) == Py_None
            && PyTuple_GET_ITEM(request, 1) == Py_None) {
            PyErr_SetString(PyExc_ValueError, "Database key exceeds supported metadata field widths");
            goto done;
        }
    }
    prefixes = PyDict_Keys(unique);
    if (!prefixes || PyList_Sort(prefixes) < 0) goto done;
    Py_ssize_t kept = 0, count = PyList_GET_SIZE(prefixes);
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *prefix = PyList_GET_ITEM(prefixes, i);
        if (!kept || !is_prefix(PyList_GET_ITEM(prefixes, kept - 1), prefix)) {
            if (kept != i) {
                if (PyList_SetItem(prefixes, kept, Py_NewRef(prefix)) < 0) goto done;
            }
            ++kept;
        }
    }
    if (PyList_SetSlice(prefixes, kept, count, NULL) < 0) goto done;
    result = PyTuple_Pack(2, prefixes, requests);
done:
    Py_DECREF(keys); Py_XDECREF(unique); Py_XDECREF(prefixes); Py_XDECREF(requests);
    return result;
}

typedef struct {
    Py_buffer buffer;
    PyObject *fields;
    uint32_t ordinal;
    int legacy;
} PtMetaRecord;

typedef struct { Py_ssize_t first, count; } PtMetaSpan;

static int compare_bytes(const unsigned char *a, Py_ssize_t na,
                          const unsigned char *b, Py_ssize_t nb)
{
    int result = memcmp(a, b, (size_t)(na < nb ? na : nb));
    return result ? result : na < nb ? -1 : na > nb ? 1 : 0;
}

static int compare_records(const void *left, const void *right)
{
    const PtMetaRecord *a = *(PtMetaRecord *const *)left;
    const PtMetaRecord *b = *(PtMetaRecord *const *)right;
    if (a->ordinal != b->ordinal) return a->ordinal < b->ordinal ? -1 : 1;
    return compare_bytes(a->buffer.buf, a->buffer.len, b->buffer.buf, b->buffer.len);
}

static int compare_raw_records(const void *left, const void *right)
{
    const PtMetaRecord *a = *(PtMetaRecord *const *)left;
    const PtMetaRecord *b = *(PtMetaRecord *const *)right;
    return compare_bytes(a->buffer.buf, a->buffer.len, b->buffer.buf, b->buffer.len);
}

static Py_ssize_t covered_query(PyObject *prefixes, PyObject *target)
{
    if (target == Py_None) return -1;
    Py_ssize_t low = 0, high = PySequence_Fast_GET_SIZE(prefixes);
    while (low < high) {
        Py_ssize_t middle = low + (high - low) / 2;
        PyObject *prefix = PySequence_Fast_GET_ITEM(prefixes, middle);
        if (compare_bytes((unsigned char *)PyBytes_AS_STRING(prefix), PyBytes_GET_SIZE(prefix),
                            (unsigned char *)PyBytes_AS_STRING(target), PyBytes_GET_SIZE(target)) <= 0)
            low = middle + 1;
        else high = middle;
    }
    return low && is_prefix(PySequence_Fast_GET_ITEM(prefixes, low - 1), target) ? low - 1 : -1;
}

static PyObject *metadata_select(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *keys_arg, *requests, *prefixes, *response, *factory;
    int packed = 0, missing = 0;
    if (!PyArg_ParseTuple(args, "OOOOO|pp:metadata_select", &keys_arg, &requests,
                            &prefixes, &response, &factory, &packed, &missing)) return NULL;
    if (!PyList_Check(requests) || !PyList_Check(prefixes)) {
        PyErr_SetString(PyExc_TypeError, "Invalid metadata query plan");
        return NULL;
    }
    PyObject *keys = PySequence_Tuple(keys_arg);
    PyObject *replies = PySequence_Tuple(response);
    PyObject *plans = PySequence_Tuple(requests), *bounds = PySequence_Tuple(prefixes);
    PyObject *result = NULL, *sets = NULL;
    PtMetaRecord *records = NULL;
    PtMetaRecord **selected = NULL;
    PtMetaSpan *spans = NULL;
    Py_ssize_t total = 0, acquired = 0, queries = bounds ? PyTuple_GET_SIZE(bounds) : 0;
    if (!keys || !replies || !plans || !bounds) goto done;
    if (PySequence_Fast_GET_SIZE(keys) != PyTuple_GET_SIZE(plans)
        || PySequence_Fast_GET_SIZE(replies) != queries) {
        PyErr_SetString(PyExc_ValueError, "Metadata query/reply count mismatch");
        goto done;
    }
    for (Py_ssize_t i = 0; i < queries; ++i)
        if (!PyBytes_Check(PyTuple_GET_ITEM(bounds, i))) {
            PyErr_SetString(PyExc_TypeError, "Metadata prefixes must be bytes");
            goto done;
        }
    for (Py_ssize_t i = 1; i < queries; ++i) {
        PyObject *a = PyTuple_GET_ITEM(bounds, i - 1), *b = PyTuple_GET_ITEM(bounds, i);
        if (compare_bytes((unsigned char *)PyBytes_AS_STRING(a), PyBytes_GET_SIZE(a),
                            (unsigned char *)PyBytes_AS_STRING(b), PyBytes_GET_SIZE(b)) >= 0
            || is_prefix(a, b)) {
            PyErr_SetString(PyExc_ValueError, "Metadata prefixes must be sorted and disjoint");
            goto done;
        }
    }
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(keys); ++i)
        if (!PyUnicode_Check(PySequence_Fast_GET_ITEM(keys, i))) {
            PyErr_SetString(PyExc_TypeError, "Metadata keys must be strings");
            goto done;
        }
    sets = PyList_New(queries);
    if (!sets) goto done;
    for (Py_ssize_t i = 0; i < queries; ++i) {
        PyObject *set = PySequence_Tuple(PySequence_Fast_GET_ITEM(replies, i));
        if (!set) goto done;
        PyList_SET_ITEM(sets, i, set);
        Py_ssize_t count = PySequence_Fast_GET_SIZE(set);
        if (count > PY_SSIZE_T_MAX - total) { PyErr_NoMemory(); goto done; }
        total += count;
    }
    records = PyMem_Calloc((size_t)(total ? total : 1), sizeof(*records));
    selected = PyMem_Calloc((size_t)(total ? total : 1), sizeof(*selected));
    spans = PyMem_Calloc((size_t)(queries ? queries : 1), sizeof(*spans));
    if (!records || !selected || !spans) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < queries; ++i) {
        PyObject *set = PyList_GET_ITEM(sets, i);
        spans[i] = (PtMetaSpan){ acquired, PySequence_Fast_GET_SIZE(set) };
        for (Py_ssize_t j = 0; j < spans[i].count; ++j) {
            PtMetaRecord *record = &records[acquired];
            if (PyObject_GetBuffer(PySequence_Fast_GET_ITEM(set, j), &record->buffer,
                                    PyBUF_SIMPLE) < 0) goto done;
            ++acquired;
            if (record->buffer.len != 270 && record->buffer.len != 558) {
                PyErr_Format(PyExc_ValueError, "Unsupported metadata size: %zd bytes",
                              record->buffer.len);
                goto done;
            }
            record->legacy = record->buffer.len == 558;
            record->ordinal = read32((unsigned char *)record->buffer.buf
                                      + (record->legacy ? 512 : 224));
        }
    }
    result = PyList_New(PySequence_Fast_GET_SIZE(keys));
    if (!result) goto done;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(keys); ++i) {
        PyObject *request = PyTuple_GET_ITEM(plans, i);
        if (!PyTuple_Check(request) || PyTuple_GET_SIZE(request) != 2) {
            PyErr_SetString(PyExc_ValueError, "Invalid metadata key plan"); goto failed;
        }
        Py_ssize_t chosen[2], count = 0;
        for (int layout = 0; layout < 2; ++layout) {
            PyObject *prefix = PyTuple_GET_ITEM(request, layout);
            if (prefix != Py_None && !PyBytes_Check(prefix)) {
                PyErr_SetString(PyExc_TypeError, "Invalid metadata prefix"); goto failed;
            }
            chosen[layout] = covered_query(bounds, prefix);
            if (prefix != Py_None && chosen[layout] < 0) {
                PyErr_SetString(PyExc_ValueError, "Uncovered metadata query"); goto failed;
            }
        }
        for (int layout = 0; layout < 2; ++layout) {
            if (chosen[layout] < 0 || (layout && chosen[layout] == chosen[0])) continue;
            PtMetaSpan span = spans[chosen[layout]];
            for (Py_ssize_t j = 0; j < span.count; ++j) {
                PtMetaRecord *record = &records[span.first + j];
                PyObject *prefix = PyTuple_GET_ITEM(request, record->legacy);
                if (prefix == Py_None) continue;
                Py_ssize_t size = PyBytes_GET_SIZE(prefix);
                if (size <= record->buffer.len
                    && !memcmp(record->buffer.buf, PyBytes_AS_STRING(prefix), (size_t)size))
                    selected[count++] = record;
            }
        }
        if (!count && !missing) {
            PyErr_Format(PyExc_KeyError, "Db key '%U' not found", PySequence_Fast_GET_ITEM(keys, i));
            goto failed;
        }
        qsort(selected, (size_t)count, sizeof(*selected),
               packed ? compare_raw_records : compare_records);
        PyObject *metadatas = PyList_New(count);
        if (!metadatas) goto failed;
        PyList_SET_ITEM(result, i, metadatas);
        for (Py_ssize_t j = 0; j < count; ++j) {
            PtMetaRecord *record = selected[j];
            if (!record->fields)
                record->fields = decode_metadata(record->buffer.buf, record->buffer.len);
            PyObject *metadata = record->fields ? PyObject_CallOneArg(factory, record->fields) : NULL;
            if (!metadata) goto failed;
            if (packed) {
                PyObject *pair = PyTuple_Pack(2, metadata, record->buffer.obj);
                Py_DECREF(metadata);
                metadata = pair;
                if (!metadata) goto failed;
            }
            PyList_SET_ITEM(metadatas, j, metadata);
        }
    }
    goto done;
failed:
    Py_CLEAR(result);
done:
    for (Py_ssize_t i = 0; i < acquired; ++i) {
        PyBuffer_Release(&records[i].buffer); Py_XDECREF(records[i].fields);
    }
    PyMem_Free(records); PyMem_Free(selected); PyMem_Free(spans);
    Py_XDECREF(keys); Py_XDECREF(replies); Py_XDECREF(sets);
    Py_XDECREF(plans); Py_XDECREF(bounds);
    return result;
}

static PyObject *metadata_index(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *value;
    int groups;
    if (!PyArg_ParseTuple(args, "Op:metadata_index", &value, &groups)) return NULL;
    PyObject *items = PySequence_Tuple(value), *result = NULL, *seen = NULL;
    PtMetaRecord *records = NULL;
    PtMetaRecord **ordered = NULL;
    Py_ssize_t count = items ? PyTuple_GET_SIZE(items) : 0, acquired = 0;
    if (!items) goto done;
    records = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*records));
    ordered = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*ordered));
    if (!records || !ordered) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < count; ++i) {
        PtMetaRecord *record = &records[i];
        if (PyObject_GetBuffer(PyTuple_GET_ITEM(items, i), &record->buffer, PyBUF_SIMPLE) < 0)
            goto done;
        ++acquired;
        if (record->buffer.len != 270 && record->buffer.len != 558) {
            PyErr_Format(PyExc_ValueError, "Unsupported metadata size: %zd bytes", record->buffer.len);
            goto done;
        }
        record->legacy = record->buffer.len == 558;
        record->ordinal = read32((unsigned char *)record->buffer.buf
                                  + (record->legacy ? 512 : 224));
        ordered[i] = record;
    }
    if (groups) qsort(ordered, (size_t)count, sizeof(*ordered), compare_records);
    result = groups ? PyDict_New() : PyList_New(0);
    seen = PySet_New(NULL);
    if (!result || !seen) goto failed;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PtMetaRecord *record = ordered[i];
        const unsigned char *data = record->buffer.buf;
        Py_ssize_t key_width = record->legacy ? 256 : 96, header = record->legacy ? 128 : 64;
        PyObject *key = fixed_string(data, key_width);
        if (!key) goto failed;
        int known = PySet_Contains(seen, key);
        if (known < 0 || (!known && PySet_Add(seen, key) < 0)) { Py_DECREF(key); goto failed; }
        if (groups) {
            PyObject *entries = PyDict_GetItemWithError(result, key);
            if (!entries && !PyErr_Occurred()) {
                entries = PyList_New(0);
                int failed = !entries || PyDict_SetItem(result, key, entries) < 0;
                Py_XDECREF(entries);
                if (failed) { Py_DECREF(key); goto failed; }
                entries = PyDict_GetItemWithError(result, key);
            }
            PyObject *col = fixed_string(data + key_width, header);
            PyObject *row = fixed_string(data + key_width + header, header);
            PyObject *pair = col && row ? PyTuple_Pack(2, col, row) : NULL;
            int failed = !entries || !pair || PyList_Append(entries, pair) < 0;
            Py_XDECREF(col); Py_XDECREF(row); Py_XDECREF(pair);
            Py_DECREF(key);
            if (failed) goto failed;
        } else {
            int failed = !known && PyList_Append(result, key) < 0;
            Py_DECREF(key);
            if (failed) goto failed;
        }
    }
    goto done;
failed:
    Py_CLEAR(result);
done:
    for (Py_ssize_t i = 0; i < acquired; ++i) PyBuffer_Release(&records[i].buffer);
    PyMem_Free(records); PyMem_Free(ordered);
    Py_XDECREF(items); Py_XDECREF(seen);
    return result;
}

static PyMethodDef metadata_methods[] = {
    { "metadata_pack", metadata_pack, METH_VARARGS, "Encode the binary-compatible metadata record." },
    { "metadata_unpack", metadata_unpack, METH_O, "Decode current or legacy metadata." },
    { "metadata_queries", metadata_queries, METH_O, "Plan deduplicated binary prefix queries." },
    { "metadata_select", metadata_select, METH_VARARGS, "Filter and order batched metadata replies." },
    { "metadata_index", metadata_index, METH_VARARGS, "Enumerate frame names or ordered series headers." },
    { NULL, NULL, 0, NULL }
};

int pt_metadata_init(PyObject *module)
{
    return PyModule_AddFunctions(module, metadata_methods);
}
