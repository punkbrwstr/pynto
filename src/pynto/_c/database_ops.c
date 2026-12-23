#include "storage.h"
#include "storage_values.h"
#include <math.h>
#include <string.h>

int pt_storage_integer_attr(PyObject *object, const char *name, int64_t *result)
{
    PyObject *value = PyObject_GetAttrString(object, name);
    if (!value) return -1;
    *result = (int64_t)PyLong_AsLongLong(value);
    Py_DECREF(value);
    return PyErr_Occurred() ? -1 : 0;
}

int pt_storage_typecode(PyObject *type)
{
    PyObject *name = PyObject_GetAttrString(type, "name");
    if (!name) return -1;
    Py_ssize_t size;
    const char *text = PyUnicode_AsUTF8AndSize(name, &size);
    int code = text && size == 1 ? text[0] : 0;
    Py_DECREF(name);
    if (code != 'F' && code != 'N' && code != 'B') {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "Invalid stored column type");
        return -1;
    }
    return code;
}

int pt_stored_column(PyObject *metadata, PtStoredColumn *column)
{
    memset(column, 0, sizeof(*column));
    if (pt_storage_integer_attr(metadata, "start", &column->start) < 0
        || pt_storage_integer_attr(metadata, "stop", &column->stop) < 0) return -1;
    if (column->stop < column->start) {
        PyErr_SetString(PyExc_ValueError, "Invalid stored column range");
        return -1;
    }
    PyObject *type = PyObject_GetAttrString(metadata, "type_");
    if (!type) return -1;
    column->type = pt_storage_typecode(type);
    Py_DECREF(type);
    if (column->type < 0) return -1;
    column->width = column->type == 'B' ? 1 : 8;
    column->key = PyObject_GetAttrString(metadata, "data_key");
    if (!column->key) return -1;
    if (!PyBytes_Check(column->key)) {
        Py_CLEAR(column->key);
        PyErr_SetString(PyExc_TypeError, "A stored column data key must be bytes");
        return -1;
    }
    return 0;
}

int pt_stored_read(PtStoredColumn *column, int64_t first, int64_t last,
                   PtStoreRead *read, Py_ssize_t *offset, Py_ssize_t *expected)
{
    int64_t start = first > column->start ? first : column->start;
    int64_t stop = last < column->stop ? last : column->stop;
    *offset = -1; *expected = 0;
    if (start >= stop) return 0;
    uint64_t length = (uint64_t)stop - (uint64_t)start;
    uint64_t pad = (uint64_t)start - (uint64_t)first;
    if (length > PY_SSIZE_T_MAX || pad > PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Stored column range overflow"); return -1;
    }
    if (pt_size_product((Py_ssize_t)length, column->width, expected) < 0) return -1;
    *offset = (Py_ssize_t)pad;
    uint64_t from = (uint64_t)start - (uint64_t)column->start;
    if (from > (uint64_t)(INT64_MAX - *expected) / column->width) {
        PyErr_SetString(PyExc_OverflowError, "Stored byte offset overflow"); return -1;
    }
    int64_t begin = (int64_t)(from * column->width);
    *read = (PtStoreRead){
        PyBytes_AS_STRING(column->key), (size_t)PyBytes_GET_SIZE(column->key),
        begin, begin + *expected - 1
    };
    return 1;
}

typedef struct {
    PtStoredColumn saved;
    Py_ssize_t offset, expected;
    Py_buffer payload;
} ReadColumn;

static PyObject *read_columns(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *store_arg, *metadata_arg;
    long long first, last;
    if (!PyArg_ParseTuple(args, "OOLL:read_columns", &store_arg, &metadata_arg,
                            &first, &last)) return NULL;
    PtStore *store = pt_store_check(store_arg);
    if (!store) return NULL;
    uint64_t span = (uint64_t)last - (uint64_t)first;
    if (last < first || span > PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_ValueError, "Invalid database result range");
        return NULL;
    }
    Py_ssize_t rows = (Py_ssize_t)span, read_count = 0, acquired = 0;
    PyObject *metadata = PySequence_Tuple(metadata_arg);
    if (!metadata) return NULL;
    Py_ssize_t count = PySequence_Fast_GET_SIZE(metadata), elements, size;
    if (!count) {
        Py_DECREF(metadata);
        PyErr_SetString(PyExc_ValueError, "A result requires at least one stored column");
        return NULL;
    }
    ReadColumn *columns = PyMem_Calloc((size_t)count, sizeof(*columns));
    PtStoreRead *reads = PyMem_Calloc((size_t)count, sizeof(*reads));
    PyObject *response = NULL, *result = NULL, *owner = NULL;
    if (!columns || !reads) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < count; ++i) {
        ReadColumn *column = &columns[i];
        if (pt_stored_column(PySequence_Fast_GET_ITEM(metadata, i), &column->saved) < 0)
            goto done;
        ++acquired;
        int active = pt_stored_read(&column->saved, first, last, &reads[read_count],
                                      &column->offset, &column->expected);
        if (active < 0) goto done;
        read_count += active;
    }
    int type = columns[0].saved.type, width = type == 'B' ? 1 : 8;
    if (pt_size_product(rows, count, &elements) < 0
        || pt_size_product(elements, width, &size) < 0) goto done;
    response = pt_store_reads(store, reads, read_count);
    if (!response) goto done;
    if (!PyList_Check(response) || PyList_GET_SIZE(response) != read_count) {
        PyErr_SetString(PyExc_ValueError, "Database read response count mismatch"); goto done;
    }
    Py_ssize_t reply = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        ReadColumn *column = &columns[i];
        if (!column->expected) continue;
        if (PyObject_GetBuffer(PyList_GET_ITEM(response, reply++), &column->payload,
                                PyBUF_SIMPLE) < 0) goto done;
        if (column->payload.len != column->expected) {
            PyErr_Format(PyExc_ValueError,
                "Truncated or corrupt saved column: expected %zd bytes, received %zd",
                column->expected, column->payload.len);
            goto done;
        }
    }
    if (count == 1 && size && columns[0].expected == size && pt_storage_little_endian()
        && pt_reply_writable(columns[0].payload.obj)) {
        store->borrowed_result_bytes += (unsigned long long)size;
        result = Py_BuildValue("(Oi)", columns[0].payload.obj, 0);
        goto done;
    }
    owner = pt_buffer_new(size);
    if (!owner) goto done;
    unsigned char *out = ((PtBuffer *)owner)->data;
    int flags = 0;
    Py_BEGIN_ALLOW_THREADS
    if (type == 'F') {
        double *PT_RESTRICT values = (double *)out;
        for (Py_ssize_t i = 0; i < elements; ++i) values[i] = NAN;
    } else memset(out, 0, (size_t)size);
    for (Py_ssize_t i = 0; i < count; ++i) {
        ReadColumn *column = &columns[i];
        if (!column->expected) continue;
        const unsigned char *PT_RESTRICT data = column->payload.buf;
        Py_ssize_t length = column->expected / column->saved.width;
        unsigned char *target = out + (i * rows + column->offset) * width;
        if (type == column->saved.type && (width == 1 || pt_storage_little_endian())) {
            memcpy(target, data, (size_t)column->expected);
        } else if (type == 'F') {
            double *PT_RESTRICT values = (double *)target;
            if (column->saved.type == 'N')
                for (Py_ssize_t r = 0; r < length; ++r)
                    values[r] = (double)pt_storage_i64(data + r * 8);
            else if (column->saved.type == 'B')
                for (Py_ssize_t r = 0; r < length; ++r) values[r] = data[r] != 0;
            else for (Py_ssize_t r = 0; r < length; ++r)
                values[r] = pt_storage_f64(data + r * 8);
        } else if (type == 'N') {
            int64_t *PT_RESTRICT values = (int64_t *)target;
            if (column->saved.type == 'B')
                for (Py_ssize_t r = 0; r < length; ++r) values[r] = data[r] != 0;
            else if (column->saved.type == 'N')
                for (Py_ssize_t r = 0; r < length; ++r) values[r] = pt_storage_i64(data + r * 8);
            else for (Py_ssize_t r = 0; r < length; ++r) {
                double value = pt_storage_f64(data + r * 8);
                if (!isfinite(value) || value < -9223372036854775808.
                    || value >= 9223372036854775808.) {
                    values[r] = INT64_MIN; flags |= 8;
                } else values[r] = (int64_t)value;
            }
        } else {
            unsigned char *PT_RESTRICT values = target;
            if (column->saved.type == 'N')
                for (Py_ssize_t r = 0; r < length; ++r) values[r] = pt_storage_i64(data + r * 8) != 0;
            else for (Py_ssize_t r = 0; r < length; ++r) values[r] = pt_storage_f64(data + r * 8) != 0;
        }
    }
    Py_END_ALLOW_THREADS
    store->result_copy_bytes += (unsigned long long)size;
    result = Py_BuildValue("(Oi)", owner, flags);
done:
    for (Py_ssize_t i = 0; i < acquired; ++i) {
        Py_XDECREF(columns[i].saved.key);
        if (columns[i].payload.obj) PyBuffer_Release(&columns[i].payload);
    }
    PyMem_Free(columns); PyMem_Free(reads);
    Py_DECREF(metadata); Py_XDECREF(response); Py_XDECREF(owner);
    return result;
}

static PyObject *transfer_column(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *source_arg, *destination_arg, *metadata, *key, *remove, *packed;
    long long first, last, offset;
    if (!PyArg_ParseTuple(args, "OOOLLOLOO:transfer_column", &source_arg,
                            &destination_arg, &metadata, &first, &last, &key,
                            &offset, &remove, &packed)) return NULL;
    PtStore *source = pt_store_check(source_arg), *destination = pt_store_check(destination_arg);
    if (!source || !destination) return NULL;
    if (!PyBytes_Check(key) || offset < 0) {
        PyErr_SetString(PyExc_ValueError, "A transfer requires a binary key and nonnegative byte offset");
        return NULL;
    }
    PtStoredColumn column = {0};
    PyObject *reply = NULL, *commands = NULL, *result = NULL;
    Py_buffer payload = {0}, added = {0}, removed = {0};
    if (pt_stored_column(metadata, &column) < 0) goto done;
    if (first < column.start || last > column.stop || last < first) {
        PyErr_SetString(PyExc_ValueError, "Transfer range lies outside stored data"); goto done;
    }
    if (PyObject_GetBuffer(packed, &added, PyBUF_SIMPLE) < 0
        || (remove != Py_None && PyObject_GetBuffer(remove, &removed, PyBUF_SIMPLE) < 0))
        goto done;
    if ((added.len != 270 && added.len != 558)
        || (removed.obj && removed.len != 270 && removed.len != 558)) {
        PyErr_SetString(PyExc_ValueError, "Invalid packed metadata in transfer"); goto done;
    }
    PtStoreRead read;
    Py_ssize_t pad, expected;
    int active = pt_stored_read(&column, first, last, &read, &pad, &expected);
    if (active < 0) goto done;
    if (offset > INT64_MAX - expected) {
        PyErr_SetString(PyExc_OverflowError, "Transferred byte range overflow"); goto done;
    }
    reply = active ? pt_store_reads(source, &read, 1)
        : Py_BuildValue("[y#]", "", (Py_ssize_t)0);
    if (!reply) goto done;
    PyObject *data = PyList_GET_ITEM(reply, 0);
    if (PyObject_GetBuffer(data, &payload, PyBUF_SIMPLE) < 0) goto done;
    if (payload.len != expected) {
        PyErr_SetString(PyExc_ValueError, "Truncated or corrupt saved column during transfer");
        goto done;
    }
    commands = Py_BuildValue("[(sOLO)]", "SETRANGE", key, offset, data);
    if (!commands) goto done;
    if (remove != Py_None) {
        PyObject *command = Py_BuildValue("(ssO)", "ZREM", "p2m", remove);
        int failed = !command || PyList_Append(commands, command) < 0;
        Py_XDECREF(command);
        if (failed) goto done;
    }
    PyObject *command = Py_BuildValue("(ssiO)", "ZADD", "p2m", 0, packed);
    int failed = !command || PyList_Append(commands, command) < 0;
    Py_XDECREF(command);
    if (failed) goto done;
    PyObject *written = pt_store_run(destination, commands, 1, 0);
    if (written) { Py_DECREF(written); result = Py_NewRef(Py_None); }
done:
    if (payload.obj) PyBuffer_Release(&payload);
    if (added.obj) PyBuffer_Release(&added);
    if (removed.obj) PyBuffer_Release(&removed);
    Py_XDECREF(column.key); Py_XDECREF(reply); Py_XDECREF(commands);
    return result;
}

static PyMethodDef database_methods[] = {
    { "read_columns", read_columns, METH_VARARGS, "Read typed columns into a writable column-major buffer." },
    { "write_columns", pt_write_columns, METH_VARARGS, "Plan and commit compatible series upserts." },
    { "delete_columns", pt_delete_columns, METH_VARARGS, "Delete series data and packed metadata transactionally." },
    { "transfer_column", transfer_column, METH_VARARGS, "Transfer owned binary series data without a Python bytes copy." },
    { NULL, NULL, 0, NULL }
};

int pt_database_init(PyObject *module)
{
    return PyModule_AddFunctions(module, database_methods);
}
