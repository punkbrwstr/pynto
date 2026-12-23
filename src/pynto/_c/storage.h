#ifndef PYNTO_STORAGE_H
#define PYNTO_STORAGE_H

#include "core.h"
#include <hiredis.h>
#include <sqlite3.h>

#if HIREDIS_MAJOR < 1 || (HIREDIS_MAJOR == 1 && HIREDIS_MINOR < 2)
#error "Pynto requires hiredis 1.2.0 or newer"
#endif
#if SQLITE_VERSION_NUMBER < 3034000
#error "Pynto requires SQLite 3.34.0 or newer"
#endif

enum { PT_REDIS = 1, PT_SQLITE = 2, PT_STORE_RESPONSE = -100 };

typedef struct PtIdleRedis {
    redisContext *context;
    struct PtIdleRedis *next;
} PtIdleRedis;

typedef struct PtSqlStatement PtSqlStatement;

typedef struct {
    PyObject_HEAD
    int backend, closed, initialized, read_only;
    PyObject *host, *path, *username, *password, *client_name;
    int port, database, keepalive;
    double connect_timeout, socket_timeout;
    Py_ssize_t max_connections, connections, active;
    PtIdleRedis *idle;
    sqlite3 *sqlite;
    PtSqlStatement *statements;
    PyThread_type_lock lock;
    PyObject *allowed_reads;
    unsigned long long process_id, io_nanoseconds;
    unsigned long long commands, batches, received_bytes, connects;
    unsigned long long write_copy_bytes, result_copy_bytes, borrowed_result_bytes;
} PtStore;

typedef struct {
    int argc;
    const char **argv;
    size_t *lengths;
    Py_buffer *buffers;
    PyObject *arguments, *encoded;
} PtCommand;

typedef struct {
    const char *key;
    size_t key_size;
    int64_t first, last;
} PtStoreRead;

typedef struct {
    PyObject *key;
    int64_t start, stop;
    int type, width;
} PtStoredColumn;

extern PyTypeObject PtRedisStoreType, PtSQLiteStoreType;
extern PyObject *PtStorageError;

int pt_storage_init(PyObject *module);
int pt_metadata_init(PyObject *module);
int pt_database_init(PyObject *module);
int pt_store_error(int backend, int code, const char *message);
double pt_store_clock(void);
int pt_store_permit(PtStore *store, PtCommand *commands, Py_ssize_t count);
int pt_commands_parse(PyObject *value, PtCommand **commands, Py_ssize_t *count);
void pt_commands_free(PtCommand *commands, Py_ssize_t count);
int pt_command_is(PtCommand *command, const char *name);
int pt_command_integer(PtCommand *command, int index, int64_t *value);
PyObject *pt_reply_python(redisReply **slot, int views, unsigned long long *bytes);
int pt_reply_writable(PyObject *owner);
PtStore *pt_store_check(PyObject *object);
PyObject *pt_store_run(PtStore *store, PyObject *commands, int transaction, int views);
PyObject *pt_store_reads(PtStore *store, PtStoreRead *reads, Py_ssize_t count);
int pt_stored_column(PyObject *metadata, PtStoredColumn *column);
int pt_stored_read(PtStoredColumn *column, int64_t first, int64_t last,
                   PtStoreRead *read, Py_ssize_t *offset, Py_ssize_t *expected);
int pt_storage_integer_attr(PyObject *object, const char *name, int64_t *result);
int pt_storage_typecode(PyObject *type);
PyObject *pt_write_columns(PyObject *module, PyObject *args);
PyObject *pt_delete_columns(PyObject *module, PyObject *args);
PyObject *pt_redis_execute(PtStore *store, PtCommand *commands, Py_ssize_t count,
                           int transaction, int views);
PyObject *pt_sqlite_execute(PtStore *store, PtCommand *commands, Py_ssize_t count,
                            int transaction, int views);
void pt_redis_close(PtStore *store);
int pt_sqlite_setup(PtStore *store);
void pt_sqlite_finalize(PtStore *store);

#endif
