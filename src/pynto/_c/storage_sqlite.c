#include "storage.h"
#include <alloc.h>
#include <stdlib.h>
#include <string.h>

struct PtSqlStatement {
    char *sql;
    sqlite3_stmt *statement;
    PtSqlStatement *next;
};

enum {
    SQL_PING, SQL_GET, SQL_GETRANGE, SQL_SET, SQL_SETRANGE, SQL_DELETE,
    SQL_ZADD, SQL_ZREM, SQL_LEX, SQL_HSET, SQL_HMGET, SQL_HGETALL, SQL_HDEL,
    SQL_HASHKEYS, SQL_LEXKEYS, SQL_CLEAR
};

typedef struct {
    PtCommand *command;
    int operation, reverse, min_strict, max_strict, empty;
    const char *min, *max;
    size_t min_size, max_size;
    int64_t start, stop, limit, offset;
} PtSqlCommand;

static sqlite3_stmt *statement(PtStore *store, const char *sql, int *code)
{
    if (*code != SQLITE_OK) return NULL;
    for (PtSqlStatement *item = store->statements; item; item = item->next)
        if (!strcmp(item->sql, sql)) {
            sqlite3_reset(item->statement);
            sqlite3_clear_bindings(item->statement);
            return item->statement;
        }
    PtSqlStatement *item = calloc(1, sizeof(*item));
    if (!item) { *code = SQLITE_NOMEM; return NULL; }
    item->sql = sqlite3_mprintf("%s", sql);
    if (!item->sql) { free(item); *code = SQLITE_NOMEM; return NULL; }
    *code = sqlite3_prepare_v3(store->sqlite, sql, -1, SQLITE_PREPARE_PERSISTENT,
                                &item->statement, NULL);
    if (*code != SQLITE_OK) { sqlite3_free(item->sql); free(item); return NULL; }
    item->next = store->statements;
    store->statements = item;
    return item->statement;
}

void pt_sqlite_finalize(PtStore *store)
{
    while (store->statements) {
        PtSqlStatement *item = store->statements;
        store->statements = item->next;
        sqlite3_finalize(item->statement);
        sqlite3_free(item->sql);
        free(item);
    }
}

static int check_table(sqlite3 *db, const char *sql,
                        const char *const *names, const char *const *types,
                        const int *primary, int count, int required,
                        const char *rowid_table)
{
    sqlite3_stmt *query = NULL;
    int code = sqlite3_prepare_v2(db, sql, -1, &query, NULL);
    if (code != SQLITE_OK) return code;
    int rows = 0, step;
    while ((step = sqlite3_step(query)) == SQLITE_ROW) {
        const char *name = (const char *)sqlite3_column_text(query, 1);
        const char *type = (const char *)sqlite3_column_text(query, 2);
        int found = 0;
        for (int i = 0; name && type && i < count; ++i)
            if (!strcmp(name, names[i]) && !sqlite3_stricmp(type, types[i])
                && sqlite3_column_int(query, 5) == primary[i]) found = 1;
        if (!found) { code = SQLITE_SCHEMA; break; }
        ++rows;
    }
    if (code == SQLITE_OK && step != SQLITE_DONE) code = step;
    if (code == SQLITE_OK && rows && rows != count) code = SQLITE_SCHEMA;
    if (code == SQLITE_OK && required && !rows) code = SQLITE_SCHEMA;
    sqlite3_finalize(query);
    if (code == SQLITE_OK && rows && rowid_table) {
        int probe = sqlite3_table_column_metadata(db, "main", rowid_table, "rowid",
                                                   NULL, NULL, NULL, NULL, NULL);
        if (probe != SQLITE_OK) code = probe == SQLITE_NOMEM ? probe : SQLITE_SCHEMA;
    }
    return code;
}

int pt_sqlite_setup(PtStore *store)
{
    const char *data_names[] = { "key", "value" }, *data_types[] = { "BLOB", "BLOB" };
    const char *set_names[] = { "set_key", "member" }, *set_types[] = { "TEXT", "BLOB" };
    const char *hash_names[] = { "hash_key", "field", "value" };
    const char *hash_types[] = { "TEXT", "TEXT", "BLOB" };
    const int data_primary[] = {1, 0}, set_primary[] = {1, 2}, hash_primary[] = {1, 2, 0};
    int code;
    char error[512] = {0};
    Py_BEGIN_ALLOW_THREADS
    code = check_table(store->sqlite, "PRAGMA table_info('data')",
                        data_names, data_types, data_primary, 2, store->read_only, "data");
    if (code == SQLITE_OK)
        code = check_table(store->sqlite, "PRAGMA table_info('set_members')",
                            set_names, set_types, set_primary, 2, store->read_only, NULL);
    if (code == SQLITE_OK)
        code = check_table(store->sqlite, "PRAGMA table_info('hash_values')",
                            hash_names, hash_types, hash_primary, 3, store->read_only, NULL);
    if (code == SQLITE_OK && !store->read_only)
        code = sqlite3_exec(store->sqlite,
            "PRAGMA journal_mode=WAL;"
            "PRAGMA synchronous=NORMAL;"
            "CREATE TABLE IF NOT EXISTS data(key BLOB PRIMARY KEY,value BLOB NOT NULL);"
            "CREATE TABLE IF NOT EXISTS set_members("
                "set_key TEXT NOT NULL,member BLOB NOT NULL,PRIMARY KEY(set_key,member));"
            "CREATE TABLE IF NOT EXISTS hash_values("
                "hash_key TEXT NOT NULL,field TEXT NOT NULL,value BLOB NOT NULL,"
                "PRIMARY KEY(hash_key,field));", NULL, NULL, NULL);
    if (code != SQLITE_OK)
        snprintf(error, sizeof(error), "%s", code == SQLITE_SCHEMA
            ? "Unsupported SQLite schema; existing data was not modified"
            : sqlite3_errmsg(store->sqlite));
    Py_END_ALLOW_THREADS
    return code == SQLITE_OK ? 0 : pt_store_error(PT_SQLITE, code, error);
}

static int bind_bytes(sqlite3_stmt *stmt, int index, const char *data, size_t size, int text)
{
    if (!data) data = "";
    return text ? sqlite3_bind_text64(stmt, index, data, (sqlite3_uint64)size,
                                       SQLITE_STATIC, SQLITE_UTF8)
                : sqlite3_bind_blob64(stmt, index, data, (sqlite3_uint64)size, SQLITE_STATIC);
}

static int bind_arg(sqlite3_stmt *stmt, int index, PtCommand *cmd, int arg, int text)
{
    return bind_bytes(stmt, index, cmd->argv[arg], cmd->lengths[arg], text);
}

static int done(sqlite3_stmt *stmt)
{
    int code = sqlite3_step(stmt);
    sqlite3_reset(stmt);
    return code == SQLITE_DONE ? SQLITE_OK : code;
}

static redisReply *reply_new(int type, int *code)
{
    redisReply *reply = hi_calloc(1, sizeof(*reply));
    if (!reply) { *code = SQLITE_NOMEM; return NULL; }
    reply->type = type;
    return reply;
}

static redisReply *reply_integer(sqlite3_int64 number, int *code)
{
    redisReply *reply = reply_new(REDIS_REPLY_INTEGER, code);
    if (reply) reply->integer = number;
    return reply;
}

static redisReply *reply_string(const char *data, size_t size, int *code)
{
    redisReply *reply = reply_new(REDIS_REPLY_STRING, code);
    if (!reply) return NULL;
    reply->str = hi_malloc(size + 1);
    if (!reply->str) { freeReplyObject(reply); *code = SQLITE_NOMEM; return NULL; }
    reply->len = size;
    if (data && size) memcpy(reply->str, data, size);
    reply->str[size] = '\0';
    return reply;
}

static int append(redisReply *array, redisReply *value, size_t *capacity, int *code)
{
    if (!value) return -1;
    if (array->elements == *capacity) {
        size_t next = *capacity ? *capacity * 2 : 16;
        if (next < *capacity || next > (size_t)PY_SSIZE_T_MAX / sizeof(redisReply *)) {
            freeReplyObject(value); *code = SQLITE_TOOBIG; return -1;
        }
        redisReply **items = hi_realloc(array->element, next * sizeof(*items));
        if (!items) { freeReplyObject(value); *code = SQLITE_NOMEM; return -1; }
        array->element = items;
        *capacity = next;
    }
    array->element[array->elements++] = value;
    return 0;
}

static redisReply *query_rows(sqlite3_stmt *stmt, int columns, int *code)
{
    redisReply *result = reply_new(REDIS_REPLY_ARRAY, code);
    size_t capacity = 0;
    if (!result) { sqlite3_reset(stmt); return NULL; }
    int step = SQLITE_DONE;
    while (*code == SQLITE_OK && (step = sqlite3_step(stmt)) == SQLITE_ROW)
        for (int column = 0; column < columns; ++column) {
            const char *data = sqlite3_column_blob(stmt, column);
            int size = sqlite3_column_bytes(stmt, column);
            if (!data && size) { *code = SQLITE_NOMEM; break; }
            if (append(result, reply_string(data, (size_t)size, code),
                        &capacity, code) < 0) break;
        }
    if (*code == SQLITE_OK && step != SQLITE_DONE) *code = step;
    sqlite3_reset(stmt);
    if (*code != SQLITE_OK) { freeReplyObject(result); return NULL; }
    return result;
}

static int length_and_rowid(PtStore *store, PtCommand *cmd,
                            sqlite3_int64 *size, sqlite3_int64 *rowid, int *found)
{
    int code = SQLITE_OK;
    sqlite3_stmt *stmt = statement(store,
        "SELECT rowid,length(value) FROM data WHERE key=?1", &code);
    if (!stmt) return code;
    code = bind_arg(stmt, 1, cmd, 1, 0);
    if (code == SQLITE_OK) {
        int step = sqlite3_step(stmt);
        *found = step == SQLITE_ROW;
        if (*found) {
            *rowid = sqlite3_column_int64(stmt, 0);
            *size = sqlite3_column_int64(stmt, 1);
        } else if (step != SQLITE_DONE) code = step;
    }
    sqlite3_reset(stmt);
    return code;
}

static redisReply *read_blob(PtStore *store, PtSqlCommand *operation, int *code)
{
    sqlite3_int64 size = 0, rowid = 0;
    int found = 0;
    *code = length_and_rowid(store, operation->command, &size, &rowid, &found);
    if (*code != SQLITE_OK) return NULL;
    if (!found && operation->operation == SQL_GET) return reply_new(REDIS_REPLY_NIL, code);
    sqlite3_int64 start = operation->operation == SQL_GET ? 0 : operation->start;
    sqlite3_int64 stop = operation->operation == SQL_GET ? size - 1 : operation->stop;
    if (start < 0 || start >= size || stop < start) return reply_string(NULL, 0, code);
    if (stop >= size) stop = size - 1;
    sqlite3_int64 length = stop - start + 1;
    if (start > INT_MAX || length > INT_MAX) { *code = SQLITE_TOOBIG; return NULL; }
    redisReply *reply = reply_string(NULL, (size_t)length, code);
    if (!reply) return NULL;
    sqlite3_blob *blob = NULL;
    *code = sqlite3_blob_open(store->sqlite, "main", "data", "value", rowid, 0, &blob);
    if (*code == SQLITE_OK)
        *code = sqlite3_blob_read(blob, reply->str, (int)length, (int)start);
    if (blob) {
        int closed = sqlite3_blob_close(blob);
        if (*code == SQLITE_OK) *code = closed;
    }
    if (*code != SQLITE_OK) { freeReplyObject(reply); return NULL; }
    return reply;
}

static redisReply *write_range(PtStore *store, PtSqlCommand *operation, int *code)
{
    PtCommand *cmd = operation->command;
    sqlite3_int64 size = 0, rowid = 0;
    int found = 0;
    *code = length_and_rowid(store, cmd, &size, &rowid, &found);
    if (*code != SQLITE_OK) return NULL;
    if (!cmd->lengths[3]) return reply_integer(size, code);
    sqlite3_int64 end = operation->start + (sqlite3_int64)cmd->lengths[3];
    if (end > sqlite3_limit(store->sqlite, SQLITE_LIMIT_LENGTH, -1)) {
        *code = SQLITE_TOOBIG; return NULL;
    }
    sqlite3_stmt *stmt = NULL;
    if (!found) {
        stmt = statement(store,
            "INSERT INTO data(key,value) VALUES(?1,zeroblob(?2))", code);
        if (stmt) *code = bind_arg(stmt, 1, cmd, 1, 0);
        if (*code == SQLITE_OK) *code = sqlite3_bind_int64(stmt, 2, end);
        if (*code == SQLITE_OK) *code = done(stmt);
        rowid = sqlite3_last_insert_rowid(store->sqlite);
    } else if (end > size) {
        stmt = statement(store,
            "UPDATE data SET value=CAST(value||zeroblob(?1) AS BLOB) WHERE key=?2", code);
        if (stmt) *code = sqlite3_bind_int64(stmt, 1, end - size);
        if (*code == SQLITE_OK) *code = bind_arg(stmt, 2, cmd, 1, 0);
        if (*code == SQLITE_OK) *code = done(stmt);
    }
    sqlite3_blob *blob = NULL;
    if (*code == SQLITE_OK)
        *code = sqlite3_blob_open(store->sqlite, "main", "data", "value", rowid, 1, &blob);
    if (*code == SQLITE_OK)
        *code = sqlite3_blob_write(blob, cmd->argv[3], (int)cmd->lengths[3],
                                    (int)operation->start);
    if (blob) {
        int closed = sqlite3_blob_close(blob);
        if (*code == SQLITE_OK) *code = closed;
    }
    return *code == SQLITE_OK ? reply_integer(end > size ? end : size, code) : NULL;
}

static redisReply *write_members(PtStore *store, PtSqlCommand *op, int *code)
{
    PtCommand *cmd = op->command;
    int hash = op->operation == SQL_HSET;
    int remove = op->operation == SQL_ZREM || op->operation == SQL_HDEL;
    const char *sql = hash
        ? "INSERT OR IGNORE INTO hash_values(hash_key,field,value) VALUES(?1,?2,?3)"
        : op->operation == SQL_HDEL
        ? "DELETE FROM hash_values WHERE hash_key=?1 AND field=?2"
        : remove ? "DELETE FROM set_members WHERE set_key=?1 AND member=?2"
        : "INSERT OR IGNORE INTO set_members(set_key,member) VALUES(?1,?2)";
    sqlite3_stmt *stmt = statement(store, sql, code);
    if (!stmt) return NULL;
    sqlite3_int64 affected = 0;
    for (int i = remove ? 2 : hash ? 2 : 3; i < cmd->argc && *code == SQLITE_OK;
            i += remove ? 1 : 2) {
        sqlite3_reset(stmt); sqlite3_clear_bindings(stmt);
        *code = bind_arg(stmt, 1, cmd, 1, 1);
        if (*code == SQLITE_OK) *code = bind_arg(stmt, 2, cmd, i, hash || op->operation == SQL_HDEL);
        if (hash && *code == SQLITE_OK) *code = bind_arg(stmt, 3, cmd, i + 1, 0);
        if (*code == SQLITE_OK) *code = done(stmt);
        if (*code != SQLITE_OK) break;
        int changes = sqlite3_changes(store->sqlite);
        affected += changes;
        if (hash && !changes) {
            sqlite3_stmt *update = statement(store,
                "UPDATE hash_values SET value=?3 WHERE hash_key=?1 AND field=?2", code);
            if (update) *code = bind_arg(update, 1, cmd, 1, 1);
            if (*code == SQLITE_OK) *code = bind_arg(update, 2, cmd, i, 1);
            if (*code == SQLITE_OK) *code = bind_arg(update, 3, cmd, i + 1, 0);
            if (*code == SQLITE_OK) *code = done(update);
        }
    }
    return *code == SQLITE_OK ? reply_integer(affected, code) : NULL;
}

static redisReply *hash_get(PtStore *store, PtSqlCommand *op, int *code)
{
    PtCommand *cmd = op->command;
    sqlite3_stmt *stmt = statement(store, op->operation == SQL_HGETALL
        ? "SELECT field,value FROM hash_values WHERE hash_key=?1 ORDER BY field"
        : "SELECT value FROM hash_values WHERE hash_key=?1 AND field=?2", code);
    if (!stmt) return NULL;
    if (op->operation == SQL_HGETALL) {
        *code = bind_arg(stmt, 1, cmd, 1, 1);
        return *code == SQLITE_OK ? query_rows(stmt, 2, code) : NULL;
    }
    redisReply *result = reply_new(REDIS_REPLY_ARRAY, code);
    if (!result) return NULL;
    size_t capacity = 0;
    for (int i = 2; i < cmd->argc && *code == SQLITE_OK; ++i) {
        sqlite3_reset(stmt); sqlite3_clear_bindings(stmt);
        *code = bind_arg(stmt, 1, cmd, 1, 1);
        if (*code == SQLITE_OK) *code = bind_arg(stmt, 2, cmd, i, 1);
        if (*code != SQLITE_OK) break;
        int step = sqlite3_step(stmt);
        redisReply *value = NULL;
        if (step == SQLITE_ROW)
            value = reply_string(sqlite3_column_blob(stmt, 0),
                                  (size_t)sqlite3_column_bytes(stmt, 0), code);
        else if (step == SQLITE_DONE) value = reply_new(REDIS_REPLY_NIL, code);
        else *code = step;
        if (value) append(result, value, &capacity, code);
        sqlite3_reset(stmt);
    }
    if (*code != SQLITE_OK) { freeReplyObject(result); return NULL; }
    return result;
}

static redisReply *lex_query(PtStore *store, PtSqlCommand *op, int *code)
{
    if (op->empty) return reply_new(REDIS_REPLY_ARRAY, code);
    char sql[256];
    snprintf(sql, sizeof(sql),
        "SELECT member FROM set_members WHERE set_key=?1%s%s ORDER BY member %s LIMIT ?4 OFFSET ?5",
        op->min ? op->min_strict ? " AND member>?2" : " AND member>=?2" : "",
        op->max ? op->max_strict ? " AND member<?3" : " AND member<=?3" : "",
        op->reverse ? "DESC" : "ASC");
    sqlite3_stmt *stmt = statement(store, sql, code);
    if (!stmt) return NULL;
    *code = bind_arg(stmt, 1, op->command, 1, 1);
    if (*code == SQLITE_OK && op->min)
        *code = bind_bytes(stmt, 2, op->min, op->min_size, 0);
    if (*code == SQLITE_OK && op->max)
        *code = bind_bytes(stmt, 3, op->max, op->max_size, 0);
    if (*code == SQLITE_OK) *code = sqlite3_bind_int64(stmt, 4, op->limit);
    if (*code == SQLITE_OK) *code = sqlite3_bind_int64(stmt, 5, op->offset);
    return *code == SQLITE_OK ? query_rows(stmt, 1, code) : NULL;
}

static redisReply *list_keys(PtStore *store, PtSqlCommand *op, int *code)
{
    const char *prefix = op->command->argv[1];
    size_t size = op->command->lengths[1], upper_size = size;
    char *upper = size ? malloc(size) : NULL;
    if (size && !upper) { *code = SQLITE_NOMEM; return NULL; }
    if (size) memcpy(upper, prefix, size);
    while (upper_size && (unsigned char)upper[upper_size - 1] == 255) --upper_size;
    if (upper_size) ++upper[upper_size - 1];
    const char *column = op->operation == SQL_HASHKEYS ? "hash_key" : "set_key";
    const char *table = op->operation == SQL_HASHKEYS ? "hash_values" : "set_members";
    char sql[256];
    snprintf(sql, sizeof(sql), "SELECT DISTINCT %s FROM %s WHERE %s>=?1%s%s%s ORDER BY %s",
        column, table, column, upper_size ? " AND " : "", upper_size ? column : "",
        upper_size ? "<?2" : "", column);
    sqlite3_stmt *stmt = statement(store, sql, code);
    if (stmt) *code = bind_bytes(stmt, 1, prefix, size, 1);
    if (*code == SQLITE_OK && upper_size)
        *code = bind_bytes(stmt, 2, upper, upper_size, 1);
    redisReply *result = *code == SQLITE_OK ? query_rows(stmt, 1, code) : NULL;
    if (stmt) sqlite3_clear_bindings(stmt);
    free(upper);
    return result;
}

static redisReply *run_command(PtStore *store, PtSqlCommand *op, int *code)
{
    PtCommand *cmd = op->command;
    switch (op->operation) {
        case SQL_PING: {
            redisReply *reply = reply_string("PONG", 4, code);
            if (reply) reply->type = REDIS_REPLY_STATUS;
            return reply;
        }
        case SQL_GET: case SQL_GETRANGE: return read_blob(store, op, code);
        case SQL_SETRANGE: return write_range(store, op, code);
        case SQL_ZADD: case SQL_ZREM: case SQL_HSET: case SQL_HDEL:
            return write_members(store, op, code);
        case SQL_HMGET: case SQL_HGETALL: return hash_get(store, op, code);
        case SQL_LEX: return lex_query(store, op, code);
        case SQL_HASHKEYS: case SQL_LEXKEYS: return list_keys(store, op, code);
        case SQL_SET: {
            sqlite3_stmt *stmt = statement(store,
                "INSERT INTO data(key,value) VALUES(?1,?2)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value", code);
            if (stmt) *code = bind_arg(stmt, 1, cmd, 1, 0);
            if (*code == SQLITE_OK) *code = bind_arg(stmt, 2, cmd, 2, 0);
            if (*code == SQLITE_OK) *code = done(stmt);
            if (*code != SQLITE_OK) return NULL;
            redisReply *reply = reply_string("OK", 2, code);
            if (reply) reply->type = REDIS_REPLY_STATUS;
            return reply;
        }
        case SQL_DELETE: {
            const char *queries[] = {
                "DELETE FROM data WHERE key=?1",
                "DELETE FROM hash_values WHERE hash_key=?1",
                "DELETE FROM set_members WHERE set_key=?1"
            };
            int affected = 0;
            for (int i = op->start ? 0 : 1; i < (op->start ? 1 : 3); ++i) {
                sqlite3_stmt *stmt = statement(store, queries[i], code);
                if (stmt) *code = bind_arg(stmt, 1, cmd, 1, i != 0);
                if (*code == SQLITE_OK) *code = done(stmt);
                if (*code != SQLITE_OK) return NULL;
                affected |= sqlite3_changes(store->sqlite) != 0;
            }
            return reply_integer(affected, code);
        }
        case SQL_CLEAR:
            *code = sqlite3_exec(store->sqlite,
                "DELETE FROM data;DELETE FROM set_members;DELETE FROM hash_values;",
                NULL, NULL, NULL);
            return *code == SQLITE_OK ? reply_integer(1, code) : NULL;
    }
    *code = SQLITE_MISUSE;
    return NULL;
}

static int parse_bound(PtCommand *cmd, int index, const char **data, size_t *size,
                        int *strict, int *empty, int maximum)
{
    const char *value = cmd->argv[index];
    size_t length = cmd->lengths[index];
    if (length == 1 && (value[0] == '+' || value[0] == '-')) {
        if ((value[0] == '-') == maximum) *empty = 1;
        return 0;
    }
    if (!length || (value[0] != '[' && value[0] != '(')) {
        PyErr_SetString(PyExc_ValueError, "Lexical bounds require [, (, +, or -");
        return -1;
    }
    *strict = value[0] == '(';
    *data = value + 1; *size = length - 1;
    return 0;
}

static int parse_command(PtCommand *cmd, PtSqlCommand *op)
{
    op->command = cmd;
    op->limit = -1;
    int argc = cmd->argc;
    if (pt_command_is(cmd, "PING") && argc == 1) op->operation = SQL_PING;
    else if (pt_command_is(cmd, "GET") && argc == 2) op->operation = SQL_GET;
    else if (pt_command_is(cmd, "SET") && argc == 3) op->operation = SQL_SET;
    else if (pt_command_is(cmd, "GETRANGE") && argc == 4) {
        op->operation = SQL_GETRANGE;
        if (pt_command_integer(cmd, 2, &op->start) < 0
            || pt_command_integer(cmd, 3, &op->stop) < 0) return -1;
    } else if (pt_command_is(cmd, "SETRANGE") && argc == 4) {
        op->operation = SQL_SETRANGE;
        if (pt_command_integer(cmd, 2, &op->start) < 0) return -1;
        if (op->start < 0 || cmd->lengths[3] > INT64_MAX
            || op->start > INT64_MAX - (int64_t)cmd->lengths[3]) {
            PyErr_SetString(PyExc_ValueError, "Invalid or overflowing range write");
            return -1;
        }
    } else if (pt_command_is(cmd, "DEL") && argc == 2) {
        op->operation = SQL_DELETE;
        op->start = PyBytes_Check(PySequence_Fast_GET_ITEM(cmd->arguments, 1));
    } else if (pt_command_is(cmd, "ZADD") && argc >= 2 && argc % 2 == 0)
        op->operation = SQL_ZADD;
    else if (pt_command_is(cmd, "ZREM") && argc >= 2) op->operation = SQL_ZREM;
    else if (pt_command_is(cmd, "HSET") && argc >= 2 && argc % 2 == 0)
        op->operation = SQL_HSET;
    else if (pt_command_is(cmd, "HMGET") && argc >= 2) op->operation = SQL_HMGET;
    else if (pt_command_is(cmd, "HGETALL") && argc == 2) op->operation = SQL_HGETALL;
    else if (pt_command_is(cmd, "HDEL") && argc >= 3) op->operation = SQL_HDEL;
    else if (pt_command_is(cmd, "PYNTO.HASHKEYS") && argc == 2)
        op->operation = SQL_HASHKEYS;
    else if (pt_command_is(cmd, "PYNTO.LEXKEYS") && argc == 2)
        op->operation = SQL_LEXKEYS;
    else if (pt_command_is(cmd, "FLUSHDB") && argc == 1) op->operation = SQL_CLEAR;
    else if (pt_command_is(cmd, "ZRANGE") && argc == 4) {
        op->operation = SQL_LEX;
        if (pt_command_integer(cmd, 2, &op->start) < 0
            || pt_command_integer(cmd, 3, &op->stop) < 0) return -1;
        if (op->start != 0 || op->stop != -1) goto unsupported;
    } else if (pt_command_is(cmd, "ZRANGEBYLEX") || pt_command_is(cmd, "ZREVRANGEBYLEX")) {
        if (argc != 4 && argc != 7) goto unsupported;
        op->operation = SQL_LEX;
        op->reverse = pt_command_is(cmd, "ZREVRANGEBYLEX");
        if (parse_bound(cmd, op->reverse ? 3 : 2, &op->min, &op->min_size,
                        &op->min_strict, &op->empty, 0) < 0
            || parse_bound(cmd, op->reverse ? 2 : 3, &op->max, &op->max_size,
                            &op->max_strict, &op->empty, 1) < 0) return -1;
        if (argc == 7) {
            if (cmd->lengths[4] != 5 || memcmp(cmd->argv[4], "LIMIT", 5))
                goto unsupported;
            if (pt_command_integer(cmd, 5, &op->offset) < 0
                || pt_command_integer(cmd, 6, &op->limit) < 0) return -1;
            if (op->offset < 0) {
                PyErr_SetString(PyExc_ValueError, "Lexical query offset must be non-negative");
                return -1;
            }
        }
    } else goto unsupported;
    return 0;
unsupported:
    PyErr_SetString(PyExc_NotImplementedError, "Unsupported SQLite command or argument count");
    return -1;
}

PyObject *pt_sqlite_execute(PtStore *store, PtCommand *commands, Py_ssize_t count,
                            int transaction, int views)
{
    (void)transaction;
    if (!count) return PyList_New(0);
    PtSqlCommand *operations = PyMem_Calloc((size_t)count, sizeof(*operations));
    redisReply **replies = PyMem_Calloc((size_t)count, sizeof(*replies));
    if (!operations || !replies) {
        PyMem_Free(operations); PyMem_Free(replies);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < count; ++i)
        if (parse_command(&commands[i], &operations[i]) < 0) {
            PyMem_Free(operations); PyMem_Free(replies);
            return NULL;
        }
    int code = SQLITE_OK, saved = 0, poisoned = 0;
    char error[512] = {0};
    double started = pt_store_clock();
    if (started < 0) { PyMem_Free(operations); PyMem_Free(replies); return NULL; }
    Py_BEGIN_ALLOW_THREADS
    PyThread_acquire_lock(store->lock, WAIT_LOCK);
    if (!store->sqlite) code = SQLITE_MISUSE;
    else {
        code = sqlite3_exec(store->sqlite, "SAVEPOINT pynto_batch", NULL, NULL, NULL);
        saved = code == SQLITE_OK;
        for (Py_ssize_t i = 0; i < count && code == SQLITE_OK; ++i)
            replies[i] = run_command(store, &operations[i], &code);
    }
    if (code != SQLITE_OK)
        snprintf(error, sizeof(error), "%s", code == SQLITE_MISUSE
            ? "Connection is closed" : code == SQLITE_NOMEM ? "Out of memory"
            : code == SQLITE_TOOBIG ? "SQLite value is too large" : sqlite3_errmsg(store->sqlite));
    for (PtSqlStatement *item = store->statements; item; item = item->next) {
        sqlite3_reset(item->statement);
        sqlite3_clear_bindings(item->statement);
    }
    if (saved) {
        if (code == SQLITE_OK) {
            code = sqlite3_exec(store->sqlite, "RELEASE pynto_batch", NULL, NULL, NULL);
            if (code != SQLITE_OK)
                snprintf(error, sizeof(error), "%s", sqlite3_errmsg(store->sqlite));
        }
        if (code != SQLITE_OK && !sqlite3_get_autocommit(store->sqlite)) {
            int rolled_back = sqlite3_exec(store->sqlite, "ROLLBACK", NULL, NULL, NULL);
            if (rolled_back != SQLITE_OK) {
                size_t used = strlen(error);
                snprintf(error + used, sizeof(error) - used, "; rollback failed: %s; connection closed",
                           sqlite3_errmsg(store->sqlite));
                pt_sqlite_finalize(store);
                sqlite3_close_v2(store->sqlite);
                store->sqlite = NULL;
                poisoned = 1;
            }
        }
    }
    PyThread_release_lock(store->lock);
    Py_END_ALLOW_THREADS
    if (poisoned) store->closed = 1;
    double finished = pt_store_clock();
    if (finished >= started)
        store->io_nanoseconds += (unsigned long long)((finished - started) * 1e9);
    PyMem_Free(operations);
    store->commands += (unsigned long long)count; ++store->batches;
    PyObject *result = NULL;
    if (finished >= 0 && code != SQLITE_OK) pt_store_error(PT_SQLITE, code, error);
    else if (finished >= 0) {
        result = PyList_New(count);
        if (result)
            for (Py_ssize_t i = 0; i < count; ++i) {
                PyObject *value = pt_reply_python(&replies[i], views, &store->received_bytes);
                if (!value) { Py_CLEAR(result); break; }
                PyList_SET_ITEM(result, i, value);
            }
    }
    for (Py_ssize_t i = 0; i < count; ++i) freeReplyObject(replies[i]);
    PyMem_Free(replies);
    return result;
}
