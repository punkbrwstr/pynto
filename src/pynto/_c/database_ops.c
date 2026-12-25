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

typedef struct {
    PtStoredColumn saved;
    PyObject *parts, *removed, *packed, *removed_packed;
    Py_ssize_t expected, read_index;
    int whole;
    int64_t offset;
} TransferColumn;

static int transfer_command(PyObject *commands, PyObject *command)
{
    int failed = !command || PyList_Append(commands, command) < 0;
    Py_XDECREF(command);
    return failed ? -1 : 0;
}

static PyObject *transfer_metadata(PyObject *packed)
{
    PyObject *view = PyMemoryView_FromObject(packed);
    if (!view) return NULL;
    Py_buffer buffer;
    if (PyObject_GetBuffer(view, &buffer, PyBUF_SIMPLE) < 0) {
        Py_DECREF(view); return NULL;
    }
    int valid = buffer.len == 270 || buffer.len == 558;
    PyBuffer_Release(&buffer);
    if (!valid) {
        Py_DECREF(view);
        PyErr_SetString(PyExc_ValueError, "Invalid packed metadata in transfer");
        return NULL;
    }
    return view;
}

static PyObject *transfer_columns(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *source_arg, *destination_arg, *plans_arg;
    if (!PyArg_ParseTuple(args, "OOO:transfer_columns", &source_arg,
                            &destination_arg, &plans_arg)) return NULL;
    PtStore *source = pt_store_check(source_arg), *destination = pt_store_check(destination_arg);
    if (!source || !destination) return NULL;
    PyObject *plans = PySequence_Tuple(plans_arg), *reply = NULL, *result = NULL;
    PyObject *reads = PyList_New(0), *commands = PyList_New(0), *writes = PyList_New(0);
    PyObject *remove = Py_BuildValue("[ss]", "ZREM", "p2m");
    PyObject *add = Py_BuildValue("[ss]", "ZADD", "p2m");
    PyObject *zero = PyLong_FromLong(0), *empty = PyBytes_FromStringAndSize("", 0);
    TransferColumn *columns = NULL;
    Py_ssize_t count = plans ? PyTuple_GET_SIZE(plans) : 0, read_count = 0;
    if (!plans || !reads || !commands || !writes || !remove || !add || !zero || !empty)
        goto done;
    columns = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*columns));
    if (!columns) { PyErr_NoMemory(); goto done; }
    /* Freeze nested plans before metadata or buffer callbacks can mutate them. */
    for (Py_ssize_t i = 0; i < count; ++i) {
        TransferColumn *column = &columns[i];
        column->parts = PySequence_Tuple(PyTuple_GET_ITEM(plans, i));
        if (!column->parts) goto done;
        if (PyTuple_GET_SIZE(column->parts) != 8) {
            PyErr_SetString(PyExc_ValueError, "A transfer plan requires eight fields"); goto done;
        }
        PyObject *removed = PySequence_Tuple(PyTuple_GET_ITEM(column->parts, 5));
        if (!removed) goto done;
        column->removed = PyTuple_New(PyTuple_GET_SIZE(removed));
        if (!column->removed) { Py_DECREF(removed); goto done; }
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(removed); ++j) {
            PyObject *record = PySequence_Tuple(PyTuple_GET_ITEM(removed, j));
            if (!record) { Py_DECREF(removed); goto done; }
            PyTuple_SET_ITEM(column->removed, j, record);
            if (PyTuple_GET_SIZE(record) != 2
                || (PyTuple_GET_ITEM(record, 0) != Py_None
                    && !PyBytes_Check(PyTuple_GET_ITEM(record, 0)))) {
                Py_DECREF(removed);
                PyErr_SetString(PyExc_ValueError, "Invalid removed transfer record"); goto done;
            }
        }
        Py_DECREF(removed);
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        TransferColumn *column = &columns[i];
        PyObject *metadata = PyTuple_GET_ITEM(column->parts, 0);
        PyObject *key = PyTuple_GET_ITEM(column->parts, 3);
        int64_t first = PyLong_AsLongLong(PyTuple_GET_ITEM(column->parts, 1));
        int64_t last = PyLong_AsLongLong(PyTuple_GET_ITEM(column->parts, 2));
        column->offset = PyLong_AsLongLong(PyTuple_GET_ITEM(column->parts, 4));
        column->whole = PyObject_IsTrue(PyTuple_GET_ITEM(column->parts, 7));
        if (PyErr_Occurred() || column->whole < 0) goto done;
        if (!PyBytes_Check(key) || column->offset < 0) {
            PyErr_SetString(PyExc_ValueError,
                "A transfer requires a binary key and nonnegative byte offset"); goto done;
        }
        if (pt_stored_column(metadata, &column->saved) < 0) goto done;
        if (first < column->saved.start || last > column->saved.stop || last < first
            || (column->whole && (first != column->saved.start
                || last != column->saved.stop || column->offset))) {
            PyErr_SetString(PyExc_ValueError, "Transfer range lies outside stored data"); goto done;
        }
        column->packed = transfer_metadata(PyTuple_GET_ITEM(column->parts, 6));
        column->removed_packed = PyTuple_New(PyTuple_GET_SIZE(column->removed));
        if (!column->packed || !column->removed_packed) goto done;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(column->removed); ++j) {
            PyObject *packed = transfer_metadata(PyTuple_GET_ITEM(
                PyTuple_GET_ITEM(column->removed, j), 1));
            if (!packed) goto done;
            PyTuple_SET_ITEM(column->removed_packed, j, packed);
        }
        PtStoreRead read;
        Py_ssize_t pad;
        int active = pt_stored_read(&column->saved, first, last, &read, &pad,
                                     &column->expected);
        if (active < 0) goto done;
        if (column->offset > INT64_MAX - column->expected) {
            PyErr_SetString(PyExc_OverflowError, "Transferred byte range overflow"); goto done;
        }
        column->read_index = -1;
        if (column->whole || active) {
            column->read_index = read_count++;
            if (transfer_command(reads, column->whole
                    ? Py_BuildValue("(sO)", "GET", column->saved.key)
                    : Py_BuildValue("(sOLL)", "GETRANGE", column->saved.key,
                        (long long)read.first, (long long)read.last)) < 0) goto done;
        }
    }
    reply = pt_store_run(source, reads, 0, 1);
    if (!reply) goto done;
    if (!PyList_Check(reply) || PyList_GET_SIZE(reply) != read_count) {
        PyErr_SetString(PyExc_ValueError, "Transfer read response count mismatch"); goto done;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        TransferColumn *column = &columns[i];
        PyObject *key = PyTuple_GET_ITEM(column->parts, 3);
        PyObject *data = column->read_index < 0 ? empty
            : PyList_GET_ITEM(reply, column->read_index);
        Py_ssize_t received = 0;
        if (data != Py_None) {
            Py_buffer payload;
            if (PyObject_GetBuffer(data, &payload, PyBUF_SIMPLE) < 0) goto done;
            received = payload.len;
            PyBuffer_Release(&payload);
        }
        if (received != column->expected || (data == Py_None && column->expected)) {
            PyErr_Format(PyExc_ValueError,
                "Truncated or corrupt saved column: expected %zd bytes, received %zd",
                column->expected, received);
            goto done;
        }
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(column->removed); ++j) {
            PyObject *record = PyTuple_GET_ITEM(column->removed, j);
            PyObject *old_key = PyTuple_GET_ITEM(record, 0);
            if (old_key != Py_None
                && transfer_command(commands, Py_BuildValue("(sO)", "DEL", old_key)) < 0)
                goto done;
            if (PyList_Append(remove, PyTuple_GET_ITEM(column->removed_packed, j)) < 0)
                goto done;
        }
        PyObject *command = column->whole
            ? data == Py_None ? Py_BuildValue("(sO)", "DEL", key)
                : Py_BuildValue("(sOO)", "SET", key, data)
            : Py_BuildValue("(sOLO)", "SETRANGE", key, (long long)column->offset, data);
        if (transfer_command(writes, command) < 0
            || PyList_Append(add, zero) < 0
            || PyList_Append(add, column->packed) < 0) goto done;
    }
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(writes); ++i)
        if (PyList_Append(commands, PyList_GET_ITEM(writes, i)) < 0) goto done;
    if ((PyList_GET_SIZE(remove) > 2 && PyList_Append(commands, remove) < 0)
        || (PyList_GET_SIZE(add) > 2 && PyList_Append(commands, add) < 0)) goto done;
    PyObject *written = pt_store_run(destination, commands, 1, 0);
    if (written) { Py_DECREF(written); result = Py_NewRef(Py_None); }
done:
    if (columns)
        for (Py_ssize_t i = 0; i < count; ++i) {
            Py_XDECREF(columns[i].saved.key);
            Py_XDECREF(columns[i].parts); Py_XDECREF(columns[i].removed);
            Py_XDECREF(columns[i].packed); Py_XDECREF(columns[i].removed_packed);
        }
    PyMem_Free(columns); Py_XDECREF(plans); Py_XDECREF(reply);
    Py_XDECREF(reads); Py_XDECREF(commands); Py_XDECREF(writes);
    Py_XDECREF(remove); Py_XDECREF(add); Py_XDECREF(zero); Py_XDECREF(empty);
    return result;
}

static PyObject *transfer_column(PyObject *module, PyObject *args)
{
    PyObject *source, *destination, *metadata, *key, *remove, *packed;
    long long first, last, offset;
    if (!PyArg_ParseTuple(args, "OOOLLOLOO:transfer_column", &source,
                            &destination, &metadata, &first, &last, &key,
                            &offset, &remove, &packed)) return NULL;
    PyObject *removed = remove == Py_None ? PyList_New(0)
        : Py_BuildValue("[(OO)]", Py_None, remove);
    PyObject *plans = removed ? Py_BuildValue("[(OLLOLOOO)]", metadata, first, last,
                                               key, offset, removed, packed, Py_False) : NULL;
    PyObject *call = plans ? PyTuple_Pack(3, source, destination, plans) : NULL;
    PyObject *result = call ? transfer_columns(module, call) : NULL;
    Py_XDECREF(removed); Py_XDECREF(plans); Py_XDECREF(call);
    return result;
}

static PyObject *transfer_keys(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *source_arg, *destination_arg, *keys_arg;
    int hashes;
    if (!PyArg_ParseTuple(args, "OOOp:transfer_keys", &source_arg, &destination_arg,
                            &keys_arg, &hashes)) return NULL;
    PtStore *source = pt_store_check(source_arg), *destination = pt_store_check(destination_arg);
    if (!source || !destination) return NULL;
    PyObject *keys = PySequence_Tuple(keys_arg), *reply = NULL, *result = NULL;
    PyObject *reads = PyList_New(0), *writes = PyList_New(0), *zero = PyLong_FromLong(0);
    if (!keys || !reads || !writes || !zero) goto done;
    Py_ssize_t count = PyTuple_GET_SIZE(keys);
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *key = PyTuple_GET_ITEM(keys, i);
        if (!PyBytes_Check(key) && !PyUnicode_Check(key)) {
            PyErr_SetString(PyExc_TypeError, "Auxiliary keys must be str or bytes"); goto done;
        }
        if (transfer_command(reads, hashes ? Py_BuildValue("(sO)", "HGETALL", key)
                : Py_BuildValue("(sOii)", "ZRANGE", key, 0, -1)) < 0) goto done;
    }
    reply = pt_store_run(source, reads, 0, 1);
    if (!reply) goto done;
    if (!PyList_Check(reply) || PyList_GET_SIZE(reply) != count) {
        PyErr_SetString(PyExc_ValueError, "Auxiliary transfer response count mismatch"); goto done;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *data = PySequence_Tuple(PyList_GET_ITEM(reply, i));
        if (!data) goto done;
        Py_ssize_t fields = PyTuple_GET_SIZE(data);
        if ((hashes && fields % 2)
            || fields > (PY_SSIZE_T_MAX - 2) / (hashes ? 1 : 2)) {
            Py_DECREF(data);
            PyErr_SetString(PyExc_ValueError, "Invalid auxiliary transfer response"); goto done;
        }
        if (!fields) { Py_DECREF(data); continue; }
        PyObject *command = PyTuple_New(2 + fields * (hashes ? 1 : 2));
        if (!command) { Py_DECREF(data); goto done; }
        PyObject *name = PyUnicode_FromString(hashes ? "HSET" : "ZADD");
        if (!name) { Py_DECREF(data); Py_DECREF(command); goto done; }
        PyTuple_SET_ITEM(command, 0, name);
        PyTuple_SET_ITEM(command, 1, Py_NewRef(PyTuple_GET_ITEM(keys, i)));
        for (Py_ssize_t j = 0; j < fields; ++j)
            if (hashes) PyTuple_SET_ITEM(command, j + 2, Py_NewRef(PyTuple_GET_ITEM(data, j)));
            else {
                PyTuple_SET_ITEM(command, j * 2 + 2, Py_NewRef(zero));
                PyTuple_SET_ITEM(command, j * 2 + 3, Py_NewRef(PyTuple_GET_ITEM(data, j)));
            }
        Py_DECREF(data);
        if (transfer_command(writes, command) < 0) goto done;
    }
    PyObject *written = pt_store_run(destination, writes, 1, 0);
    if (written) { Py_DECREF(written); result = Py_NewRef(Py_None); }
done:
    Py_XDECREF(keys); Py_XDECREF(reply);
    Py_XDECREF(reads); Py_XDECREF(writes); Py_XDECREF(zero);
    return result;
}

static PyMethodDef database_methods[] = {
    { "read_columns", read_columns, METH_VARARGS, "Read typed columns into a writable column-major buffer." },
    { "write_columns", pt_write_columns, METH_VARARGS, "Plan and commit compatible series upserts." },
    { "delete_columns", pt_delete_columns, METH_VARARGS, "Delete series data and packed metadata transactionally." },
    { "transfer_column", transfer_column, METH_VARARGS, "Transfer owned binary series data without a Python bytes copy." },
    { "transfer_columns", transfer_columns, METH_VARARGS, "Copy raw columns or append ranges in a validated batch." },
    { "transfer_keys", transfer_keys, METH_VARARGS, "Transfer binary hash fields and lexical members in a batch." },
    { NULL, NULL, 0, NULL }
};

int pt_database_init(PyObject *module)
{
    return PyModule_AddFunctions(module, database_methods);
}
