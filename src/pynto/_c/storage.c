#include "storage.h"
#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

PyObject *PtStorageError;

static unsigned long long process_id(void)
{
#ifdef _WIN32
    return (unsigned long long)_getpid();
#else
    return (unsigned long long)getpid();
#endif
}

int pt_store_error(int backend, int code, const char *message)
{
    PyObject *error = PyObject_CallFunction(PtStorageError, "s", message);
    PyObject *number = PyLong_FromLong(code);
    PyObject *name = PyUnicode_FromString(backend == PT_REDIS ? "redis" : "sqlite");
    if (error && number && name
        && PyObject_SetAttrString(error, "code", number) == 0
        && PyObject_SetAttrString(error, "backend", name) == 0)
        PyErr_SetObject(PtStorageError, error);
    Py_XDECREF(error); Py_XDECREF(number); Py_XDECREF(name);
    return -1;
}

void pt_commands_free(PtCommand *commands, Py_ssize_t count)
{
    if (!commands) return;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PtCommand *command = &commands[i];
        if (command->buffers)
            for (int j = 0; j < command->argc; ++j)
                if (command->buffers[j].obj) PyBuffer_Release(&command->buffers[j]);
        PyMem_Free(command->argv); PyMem_Free(command->lengths);
        PyMem_Free(command->buffers);
        Py_XDECREF(command->arguments); Py_XDECREF(command->encoded);
    }
    PyMem_Free(commands);
}

int pt_commands_parse(PyObject *value, PtCommand **out, Py_ssize_t *count)
{
    PyObject *sequence = PySequence_Tuple(value);
    if (!sequence) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(sequence);
    PtCommand *commands = PyMem_Calloc((size_t)(n ? n : 1), sizeof(*commands));
    if (!commands) { Py_DECREF(sequence); PyErr_NoMemory(); return -1; }
    for (Py_ssize_t i = 0; i < n; ++i) {
        PtCommand *command = &commands[i];
        command->arguments = PySequence_Tuple(PySequence_Fast_GET_ITEM(sequence, i));
        command->encoded = PyList_New(0);
        if (!command->arguments || !command->encoded) goto failed;
        Py_ssize_t argc = PySequence_Fast_GET_SIZE(command->arguments);
        if (!argc || argc > INT_MAX) {
            PyErr_SetString(PyExc_ValueError, "Invalid command argument count");
            goto failed;
        }
        command->argc = (int)argc;
        command->argv = PyMem_Calloc((size_t)argc, sizeof(*command->argv));
        command->lengths = PyMem_Calloc((size_t)argc, sizeof(*command->lengths));
        command->buffers = PyMem_Calloc((size_t)argc, sizeof(*command->buffers));
        if (!command->argv || !command->lengths || !command->buffers) {
            PyErr_NoMemory(); goto failed;
        }
        for (int j = 0; j < command->argc; ++j) {
            PyObject *item = PySequence_Fast_GET_ITEM(command->arguments, j);
            if ((PyLong_Check(item) && !PyBool_Check(item)) || PyFloat_Check(item)) {
                PyObject *text = PyObject_Str(item);
                if (!text) goto failed;
                int error = PyList_Append(command->encoded, text);
                Py_DECREF(text);
                if (error < 0) goto failed;
                item = text;
            }
            if (PyUnicode_Check(item)) {
                Py_ssize_t size;
                command->argv[j] = PyUnicode_AsUTF8AndSize(item, &size);
                if (!command->argv[j]) goto failed;
                command->lengths[j] = (size_t)size;
            } else {
                if (PyObject_GetBuffer(item, &command->buffers[j], PyBUF_SIMPLE) < 0)
                    goto failed;
                command->argv[j] = command->buffers[j].buf;
                command->lengths[j] = (size_t)command->buffers[j].len;
            }
        }
    }
    Py_DECREF(sequence);
    *out = commands; *count = n;
    return 0;
failed:
    Py_DECREF(sequence); pt_commands_free(commands, n);
    return -1;
}

int pt_command_is(PtCommand *command, const char *name)
{
    size_t size = strlen(name);
    if (!command->argc || command->lengths[0] != size) return 0;
    for (size_t i = 0; i < size; ++i)
        if (toupper((unsigned char)command->argv[0][i]) != name[i]) return 0;
    return 1;
}

static PyObject *command_key(PtCommand *command)
{
    PyObject *key = PyTuple_New(command->argc);
    if (!key) return NULL;
    for (int i = 0; i < command->argc; ++i) {
        PyObject *part = PyBytes_FromStringAndSize(command->argv[i], (Py_ssize_t)command->lengths[i]);
        if (!part) { Py_DECREF(key); return NULL; }
        PyTuple_SET_ITEM(key, i, part);
    }
    return key;
}

int pt_store_permit(PtStore *store, PtCommand *commands, Py_ssize_t count)
{
    if (!store->read_only) return 0;
    const char *allowed[] = {
        "GET", "GETRANGE", "HMGET", "HGETALL", "ZRANGE", "ZRANGEBYLEX",
        "ZREVRANGEBYLEX", "SCAN", "PING", "PYNTO.HASHKEYS", "PYNTO.LEXKEYS"
    };
    for (Py_ssize_t i = 0; i < count; ++i) {
        PtCommand *command = &commands[i];
        int read = 0;
        for (size_t j = 0; j < sizeof(allowed) / sizeof(*allowed); ++j)
            if (pt_command_is(command, allowed[j])) { read = 1; break; }
        if (!read)
            return pt_store_error(store->backend,
                store->backend == PT_SQLITE ? SQLITE_READONLY : PT_STORE_RESPONSE,
                "READONLY native store does not permit this operation");
        if (store->allowed_reads) {
            PyObject *key = command_key(command);
            int present = key ? PySet_Contains(store->allowed_reads, key) : -1;
            Py_XDECREF(key);
            if (present < 0) return -1;
            if (!present) {
                PyErr_SetString(PyExc_KeyError, "Uncaptured native read");
                return -1;
            }
        }
    }
    return 0;
}

static int allowed_reads(PtStore *store, PyObject *value)
{
    if (value == Py_None) return 0;
    if (!store->read_only) {
        PyErr_SetString(PyExc_ValueError, "allowed_reads requires read_only=True"); return -1;
    }
    PtCommand *commands;
    Py_ssize_t count;
    if (pt_commands_parse(value, &commands, &count) < 0) return -1;
    PyObject *keys = PySet_New(NULL);
    for (Py_ssize_t i = 0; keys && i < count; ++i) {
        PyObject *key = command_key(&commands[i]);
        int failed = !key || PySet_Add(keys, key) < 0;
        Py_XDECREF(key);
        if (failed) Py_CLEAR(keys);
    }
    pt_commands_free(commands, count);
    store->allowed_reads = keys;
    return keys ? 0 : -1;
}

int pt_command_integer(PtCommand *command, int index, int64_t *value)
{
    if (index >= command->argc || !command->lengths[index]) {
        PyErr_SetString(PyExc_ValueError, "Missing integer command argument");
        return -1;
    }
    const unsigned char *text = (const unsigned char *)command->argv[index];
    size_t size = command->lengths[index], i = 0;
    int negative = text[0] == '-';
    if (negative || text[0] == '+') ++i;
    uint64_t number = 0, limit = negative ? (uint64_t)INT64_MAX + 1 : INT64_MAX;
    if (i == size) goto invalid;
    for (; i < size; ++i) {
        if (text[i] < '0' || text[i] > '9') goto invalid;
        unsigned digit = text[i] - '0';
        if (number > (limit - digit) / 10) goto invalid;
        number = number * 10 + digit;
    }
    *value = negative ? number == (uint64_t)INT64_MAX + 1
        ? INT64_MIN : -(int64_t)number : (int64_t)number;
    return 0;
invalid:
    PyErr_SetString(PyExc_ValueError, "Invalid or overflowing integer command argument");
    return -1;
}

static PyObject *encode_option(PyObject *value)
{
    if (value == Py_None) return Py_NewRef(Py_None);
    if (PyBytes_Check(value)) return Py_NewRef(value);
    if (PyUnicode_Check(value)) return PyUnicode_AsUTF8String(value);
    PyErr_SetString(PyExc_TypeError, "Connection strings must be str, bytes, or None");
    return NULL;
}

static double timeout_option(PyObject *value)
{
    if (value == Py_None) return -1;
    double result = PyFloat_AsDouble(value);
    if ((!isfinite(result) || result < 0 || result > INT_MAX) && !PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "Connection timeouts must be finite and non-negative");
    return result;
}

static int redis_init(PtStore *self, PyObject *args, PyObject *kwargs)
{
    static char *names[] = { "host", "port", "path", "username", "password", "db",
        "connect_timeout", "socket_timeout", "max_connections", "client_name",
        "keepalive", "read_only", "allowed_reads", NULL };
    PyObject *host = NULL, *path = Py_None, *username = Py_None, *password = Py_None;
    PyObject *connect = Py_None, *timeout = Py_None, *name = Py_None;
    PyObject *allowed = Py_None;
    int port = 6379, database = 0, keepalive = 0, read_only = 0;
    Py_ssize_t maximum = PY_SSIZE_T_MAX;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|OiOOOiOOnOppO:RedisStore", names,
            &host, &port, &path, &username, &password, &database, &connect, &timeout,
            &maximum, &name, &keepalive, &read_only, &allowed)) return -1;
    if (self->initialized || self->closed) {
        PyErr_SetString(PyExc_RuntimeError, "A native store cannot be reinitialized");
        return -1;
    }
    self->initialized = -1;
    self->backend = PT_REDIS;
    self->process_id = process_id(); self->read_only = read_only;
    self->port = port; self->database = database; self->keepalive = keepalive;
    self->max_connections = maximum;
    self->host = host && host != Py_None ? encode_option(host) : PyBytes_FromString("localhost");
    self->path = encode_option(path); self->username = encode_option(username);
    self->password = encode_option(password); self->client_name = encode_option(name);
    self->connect_timeout = timeout_option(connect);
    if (PyErr_Occurred()) return -1;
    self->socket_timeout = timeout_option(timeout);
    if (PyErr_Occurred()) return -1;
    if (!self->host || !self->path || !self->username || !self->password
        || !self->client_name) return -1;
    if (memchr(PyBytes_AS_STRING(self->host), 0, (size_t)PyBytes_GET_SIZE(self->host))
        || (self->path != Py_None
            && memchr(PyBytes_AS_STRING(self->path), 0, (size_t)PyBytes_GET_SIZE(self->path)))) {
        PyErr_SetString(PyExc_ValueError, "Redis host/path cannot contain NUL bytes");
        return -1;
    }
    if (port < 1 || port > 65535 || database < 0 || maximum < 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid Redis port, database, or connection limit");
        return -1;
    }
    if (allowed_reads(self, allowed) < 0) return -1;
    if (self->closed) {
        PyErr_SetString(PyExc_RuntimeError, "Store closed during initialization"); return -1;
    }
    self->initialized = 1;
    return 0;
}

static int sqlite_init(PtStore *self, PyObject *args, PyObject *kwargs)
{
    static char *names[] = { "path", "timeout", "read_only", "allowed_reads", NULL };
    const char *path;
    double timeout = 5;
    int read_only = 0;
    PyObject *allowed = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "s|dpO:SQLiteStore", names,
                                     &path, &timeout, &read_only, &allowed)) return -1;
    if (self->initialized || self->closed) {
        PyErr_SetString(PyExc_RuntimeError, "A native store cannot be reinitialized");
        return -1;
    }
    self->initialized = -1;
    if (!isfinite(timeout) || timeout < 0 || timeout > INT_MAX / 1000.) {
        PyErr_SetString(PyExc_ValueError, "Invalid SQLite busy timeout");
        return -1;
    }
    self->backend = PT_SQLITE;
    self->process_id = process_id(); self->read_only = read_only;
    if (allowed_reads(self, allowed) < 0) return -1;
    if (self->closed) {
        PyErr_SetString(PyExc_RuntimeError, "Store closed during initialization"); return -1;
    }
    self->lock = PyThread_allocate_lock();
    if (!self->lock) { PyErr_NoMemory(); return -1; }
    int result;
    Py_BEGIN_ALLOW_THREADS
    result = sqlite3_open_v2(path, &self->sqlite,
        (read_only ? SQLITE_OPEN_READONLY : SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE)
            | SQLITE_OPEN_FULLMUTEX, NULL);
    Py_END_ALLOW_THREADS
    if (result != SQLITE_OK) {
        pt_store_error(PT_SQLITE, result,
            self->sqlite ? sqlite3_errmsg(self->sqlite) : "Cannot open SQLite database");
        goto failed;
    }
    if (self->closed) {
        PyErr_SetString(PyExc_RuntimeError, "Store closed during initialization"); goto failed;
    }
    sqlite3_extended_result_codes(self->sqlite, 1);
    sqlite3_busy_timeout(self->sqlite, (int)(timeout * 1000));
    if (pt_sqlite_setup(self) < 0) goto failed;
    if (self->closed) {
        PyErr_SetString(PyExc_RuntimeError, "Store closed during initialization"); goto failed;
    }
    self->initialized = 1;
    return 0;
failed:
    pt_sqlite_finalize(self);
    if (self->sqlite) sqlite3_close_v2(self->sqlite);
    self->sqlite = NULL;
    self->closed = 1;
    return -1;
}

static PyObject *store_close(PtStore *self, PyObject *unused)
{
    (void)unused;
    if (self->closed) Py_RETURN_NONE;
    if (self->process_id && self->process_id != process_id() && self->backend == PT_SQLITE) {
        pt_store_error(PT_SQLITE, SQLITE_MISUSE,
            "SQLite connections cannot be shared after fork; create a new SQLiteConnection");
        return NULL;
    }
    self->closed = 1;
    if (self->initialized < 0) Py_RETURN_NONE;
    if (self->backend == PT_REDIS) pt_redis_close(self);
    else if (self->lock) {
        int result = SQLITE_OK;
        char error[512] = {0};
        Py_BEGIN_ALLOW_THREADS
        PyThread_acquire_lock(self->lock, WAIT_LOCK);
        if (self->sqlite) {
            pt_sqlite_finalize(self);
            result = sqlite3_close_v2(self->sqlite);
            if (result == SQLITE_OK) self->sqlite = NULL;
            else snprintf(error, sizeof(error), "%s", sqlite3_errmsg(self->sqlite));
        }
        PyThread_release_lock(self->lock);
        Py_END_ALLOW_THREADS
        if (result != SQLITE_OK) {
            pt_store_error(PT_SQLITE, result, error);
            return NULL;
        }
    }
    Py_RETURN_NONE;
}

static void store_dealloc(PtStore *self)
{
    pt_redis_close(self);
    // SQLite and its inherited locks must not be used by a forked child.
    if (!self->process_id || self->process_id == process_id()) {
        pt_sqlite_finalize(self);
        if (self->sqlite) sqlite3_close_v2(self->sqlite);
        if (self->lock) PyThread_free_lock(self->lock);
    }
    Py_XDECREF(self->host); Py_XDECREF(self->path);
    Py_XDECREF(self->username); Py_XDECREF(self->password);
    Py_XDECREF(self->client_name);
    Py_XDECREF(self->allowed_reads);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *store_execute(PtStore *self, PyObject *args, PyObject *kwargs)
{
    static char *names[] = { "commands", "transaction", "views", NULL };
    PyObject *value;
    int transaction = 0, views = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|pp:execute", names,
                                      &value, &transaction, &views)) return NULL;
    return pt_store_run(self, value, transaction, views);
}

PtStore *pt_store_check(PyObject *object)
{
    if (!Py_IS_TYPE(object, &PtRedisStoreType) && !Py_IS_TYPE(object, &PtSQLiteStoreType)) {
        PyErr_SetString(PyExc_TypeError, "Expected a native Redis or SQLite store");
        return NULL;
    }
    PtStore *store = (PtStore *)object;
    if (store->closed || store->initialized != 1) {
        pt_store_error(store->backend,
            store->backend == PT_SQLITE ? SQLITE_MISUSE : REDIS_ERR_OTHER,
            "Connection is closed");
        return NULL;
    }
    unsigned long long pid = process_id();
    if (pid != store->process_id) {
        if (store->backend == PT_SQLITE || store->active) {
            pt_store_error(store->backend, store->backend == PT_SQLITE ? SQLITE_MISUSE : REDIS_ERR_OTHER,
                store->backend == PT_SQLITE
                    ? "SQLite connections cannot be shared after fork; create a new SQLiteConnection"
                    : "Redis store was forked during native I/O; create a new RedisConnection");
            return NULL;
        }
        pt_redis_close(store);
        store->connections = 0;
        store->process_id = pid;
    }
    return store;
}

PyObject *pt_store_run(PtStore *self, PyObject *value, int transaction, int views)
{
    if (!pt_store_check((PyObject *)self)) return NULL;
    PtCommand *commands;
    Py_ssize_t count;
    if (pt_commands_parse(value, &commands, &count) < 0) return NULL;
    PyObject *result = NULL;
    if (pt_store_check((PyObject *)self) && pt_store_permit(self, commands, count) == 0)
        result = self->backend == PT_REDIS
            ? pt_redis_execute(self, commands, count, transaction, views)
            : pt_sqlite_execute(self, commands, count, transaction, views);
    pt_commands_free(commands, count);
    return result;
}

PyObject *pt_store_reads(PtStore *store, PtStoreRead *reads, Py_ssize_t count)
{
    if (!pt_store_check((PyObject *)store)) return NULL;
    if (!count) return PyList_New(0);
    typedef struct {
        const char *argv[4];
        size_t lengths[4];
        char first[24], last[24];
    } Arguments;
    PtCommand *commands = PyMem_Calloc((size_t)count, sizeof(*commands));
    Arguments *values = PyMem_Calloc((size_t)count, sizeof(*values));
    if (!commands || !values) {
        PyMem_Free(commands); PyMem_Free(values);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        Arguments *value = &values[i];
        snprintf(value->first, sizeof(value->first), "%lld", (long long)reads[i].first);
        snprintf(value->last, sizeof(value->last), "%lld", (long long)reads[i].last);
        value->argv[0] = "GETRANGE"; value->argv[1] = reads[i].key;
        value->argv[2] = value->first; value->argv[3] = value->last;
        value->lengths[0] = 8; value->lengths[1] = reads[i].key_size;
        value->lengths[2] = strlen(value->first); value->lengths[3] = strlen(value->last);
        commands[i].argc = 4;
        commands[i].argv = value->argv;
        commands[i].lengths = value->lengths;
    }
    PyObject *result = NULL;
    if (pt_store_permit(store, commands, count) == 0)
        result = store->backend == PT_REDIS
            ? pt_redis_execute(store, commands, count, 0, 1)
            : pt_sqlite_execute(store, commands, count, 0, 1);
    PyMem_Free(commands); PyMem_Free(values);
    return result;
}
static PyObject *store_stats(PtStore *self, PyObject *args)
{
    int reset = PyObject_IsTrue(args);
    if (reset < 0) return NULL;
    PyObject *result = Py_BuildValue("{sK,sK,sK,sK,sn,sK,sK,sK,sK}",
        "commands", self->commands, "batches", self->batches,
        "received_bytes", self->received_bytes, "connects", self->connects,
        "connections", self->connections,
        "write_copy_bytes", self->write_copy_bytes,
        "result_copy_bytes", self->result_copy_bytes,
        "borrowed_result_bytes", self->borrowed_result_bytes,
        "io_nanoseconds", self->io_nanoseconds);
    if (reset) {
        self->commands = self->batches = self->received_bytes = self->connects = 0;
        self->write_copy_bytes = self->result_copy_bytes = self->borrowed_result_bytes = 0;
        self->io_nanoseconds = 0;
    }
    return result;
}

static PyMethodDef store_methods[] = {
    { "execute", (PyCFunction)(void(*)(void))store_execute,
        METH_VARARGS | METH_KEYWORDS, "Execute a native ordered command batch." },
    { "close", (PyCFunction)store_close, METH_NOARGS, "Close native connections." },
    { "stats", (PyCFunction)store_stats, METH_O, "Read optionally-reset native counters." },
    { NULL, NULL, 0, NULL }
};

PyTypeObject PtRedisStoreType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pynto._native.RedisStore",
    .tp_basicsize = sizeof(PtStore),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)redis_init,
    .tp_dealloc = (destructor)store_dealloc,
    .tp_methods = store_methods,
};

PyTypeObject PtSQLiteStoreType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pynto._native.SQLiteStore",
    .tp_basicsize = sizeof(PtStore),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)sqlite_init,
    .tp_dealloc = (destructor)store_dealloc,
    .tp_methods = store_methods,
};

int pt_storage_init(PyObject *module)
{
    if (sqlite3_libversion_number() < 3034000 || !sqlite3_threadsafe()) {
        PyErr_SetString(PyExc_ImportError,
            "Pynto requires SQLite 3.34.0 or newer built with thread safety");
        return -1;
    }
    if (PyType_Ready(&PtRedisStoreType) < 0 || PyType_Ready(&PtSQLiteStoreType) < 0)
        return -1;
    PtStorageError = PyErr_NewException("pynto._native.StorageError", NULL, NULL);
    char hiredis_version[40];
    snprintf(hiredis_version, sizeof(hiredis_version), "%d.%d.%d",
               HIREDIS_MAJOR, HIREDIS_MINOR, HIREDIS_PATCH);
    PyObject *versions = Py_BuildValue("{ss,ss}", "hiredis", hiredis_version,
                                       "sqlite", sqlite3_libversion());
    if (!PtStorageError || !versions) { Py_XDECREF(versions); return -1; }
    int error = PyModule_AddObjectRef(module, "StorageError", PtStorageError) < 0
        || PyModule_AddObjectRef(module, "RedisStore", (PyObject *)&PtRedisStoreType) < 0
        || PyModule_AddObjectRef(module, "SQLiteStore", (PyObject *)&PtSQLiteStoreType) < 0
        || PyModule_AddObjectRef(module, "storage_versions", versions) < 0;
    Py_DECREF(versions);
    return error ? -1 : 0;
}
