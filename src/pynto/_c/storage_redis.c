#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#else
#include <sys/time.h>
#endif
#include "storage.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void pt_redis_close(PtStore *store)
{
    while (store->idle) {
        PtIdleRedis *item = store->idle;
        store->idle = item->next;
        redisFree(item->context);
        PyMem_Free(item);
        --store->connections;
    }
}

static struct timeval make_timeout(double seconds)
{
    struct timeval value;
    value.tv_sec = (long)seconds;
    value.tv_usec = (long)((seconds - value.tv_sec) * 1000000.);
    return value;
}

static int startup_command(redisContext *context, int argc, const char **argv,
                            const size_t *lengths, int *code, char *error)
{
    redisReply *reply = redisCommandArgv(context, argc, argv, lengths);
    if (!reply) {
        *code = context->err;
        snprintf(error, 256, "%s", context->errstr);
        return -1;
    }
    int result = 0;
    if (reply->type == REDIS_REPLY_ERROR) {
        *code = PT_STORE_RESPONSE;
        snprintf(error, 256, "%s", reply->str);
        result = -1;
    } else if (reply->type != REDIS_REPLY_STATUS
               || reply->len != 2 || memcmp(reply->str, "OK", 2)) {
        *code = REDIS_ERR_PROTOCOL;
        snprintf(error, 256, "Unexpected Redis connection setup reply");
        result = -1;
    }
    freeReplyObject(reply);
    return result;
}

static redisContext *acquire_context(PtStore *store)
{
    if (store->idle) {
        PtIdleRedis *item = store->idle;
        redisContext *context = item->context;
        store->idle = item->next;
        PyMem_Free(item);
        ++store->active;
        return context;
    }
    if (store->connections >= store->max_connections) {
        pt_store_error(PT_REDIS, REDIS_ERR_OTHER, "Too many native Redis connections");
        return NULL;
    }
    ++store->connections; ++store->active;
    redisOptions options = {0};
    struct timeval connect, timeout;
    if (store->path != Py_None) {
        REDIS_OPTIONS_SET_UNIX(&options, PyBytes_AS_STRING(store->path));
    } else {
        REDIS_OPTIONS_SET_TCP(&options, PyBytes_AS_STRING(store->host), store->port);
    }
    if (store->connect_timeout >= 0) {
        connect = make_timeout(store->connect_timeout);
        options.connect_timeout = &connect;
    }
    if (store->socket_timeout >= 0) {
        timeout = make_timeout(store->socket_timeout);
        options.command_timeout = &timeout;
    }
    redisContext *context;
    int code = 0;
    char error[256] = {0};
    char database[32];
    snprintf(database, sizeof(database), "%d", store->database);
    Py_BEGIN_ALLOW_THREADS
    context = redisConnectWithOptions(&options);
    if (!context) { code = REDIS_ERR_OOM; snprintf(error, 256, "Cannot allocate Redis connection"); }
    else if (context->err) { code = context->err; snprintf(error, 256, "%s", context->errstr); }
    if (!code && store->password != Py_None) {
        const char *argv[3] = { "AUTH", NULL, PyBytes_AS_STRING(store->password) };
        size_t lengths[3] = { 4, 0, (size_t)PyBytes_GET_SIZE(store->password) };
        if (store->username != Py_None) {
            argv[1] = PyBytes_AS_STRING(store->username);
            lengths[1] = (size_t)PyBytes_GET_SIZE(store->username);
            startup_command(context, 3, argv, lengths, &code, error);
        } else {
            argv[1] = argv[2]; lengths[1] = lengths[2];
            startup_command(context, 2, argv, lengths, &code, error);
        }
    }
    if (!code && store->database) {
        const char *argv[] = { "SELECT", database };
        size_t lengths[] = { 6, strlen(database) };
        startup_command(context, 2, argv, lengths, &code, error);
    }
    if (!code && store->client_name != Py_None) {
        const char *argv[] = { "CLIENT", "SETNAME", PyBytes_AS_STRING(store->client_name) };
        size_t lengths[] = { 6, 7, (size_t)PyBytes_GET_SIZE(store->client_name) };
        startup_command(context, 3, argv, lengths, &code, error);
    }
    if (!code && store->keepalive && redisEnableKeepAlive(context) != REDIS_OK) {
        code = context->err; snprintf(error, 256, "%s", context->errstr);
    }
    Py_END_ALLOW_THREADS
    if (code || store->closed) {
        if (context) redisFree(context);
        --store->connections; --store->active;
        if (store->closed) pt_store_error(PT_REDIS, REDIS_ERR_OTHER, "Connection was closed");
        else if (code == REDIS_ERR_OOM) PyErr_NoMemory();
        else pt_store_error(PT_REDIS, code, error);
        return NULL;
    }
    ++store->connects;
    return context;
}

static void release_context(PtStore *store, redisContext *context, int discard)
{
    --store->active;
    PtIdleRedis *item = !discard && !store->closed && !context->err
        ? PyMem_Malloc(sizeof(*item)) : NULL;
    if (!item) { redisFree(context); --store->connections; return; }
    *item = (PtIdleRedis){ context, store->idle };
    store->idle = item;
}

PyObject *pt_redis_execute(PtStore *store, PtCommand *commands, Py_ssize_t count,
                           int transaction, int views)
{
    if (!count) return PyList_New(0);
    redisReply **replies = PyMem_Calloc((size_t)count, sizeof(*replies));
    if (!replies) return PyErr_NoMemory();
    double started = pt_store_clock();
    if (started < 0) { PyMem_Free(replies); return NULL; }
    redisContext *context = acquire_context(store);
    if (!context) { PyMem_Free(replies); return NULL; }
    int error = 0, append_error = 0;
    redisReply *executed = NULL;
    char message[256] = {0};
    int code = 0;
    Py_BEGIN_ALLOW_THREADS
    if (transaction && redisAppendCommand(context, "MULTI") != REDIS_OK) append_error = 1;
    for (Py_ssize_t i = 0; i < count && !append_error; ++i)
        if (redisAppendCommandArgv(context, commands[i].argc, commands[i].argv,
                                   commands[i].lengths) != REDIS_OK) append_error = 1;
    if (transaction && !append_error
        && redisAppendCommand(context, "EXEC") != REDIS_OK) append_error = 1;
    if (append_error) error = 1;
    if (transaction && !error) {
        for (Py_ssize_t i = 0; i <= count; ++i) {
            redisReply *queued = NULL;
            if (redisGetReply(context, (void **)&queued) != REDIS_OK) {
                error = 1; break;
            }
            if (!queued) { error = 1; break; }
            if (queued->type == REDIS_REPLY_ERROR && !code) {
                code = PT_STORE_RESPONSE;
                snprintf(message, 256, "%s", queued->str);
            }
            freeReplyObject(queued);
        }
        if (!error && redisGetReply(context, (void **)&executed) != REDIS_OK) error = 1;
    } else if (!error) {
        for (Py_ssize_t i = 0; i < count; ++i)
            if (redisGetReply(context, (void **)&replies[i]) != REDIS_OK) {
                error = 1; break;
            }
    }
    if (error) {
        code = context->err ? context->err : REDIS_ERR_OOM;
        snprintf(message, 256, "%s", context->errstr[0]
            ? context->errstr : "Redis command buffer allocation failed");
    }
    Py_END_ALLOW_THREADS
    release_context(store, context, error);
    double finished = pt_store_clock();
    if (finished >= started)
        store->io_nanoseconds += (unsigned long long)((finished - started) * 1e9);
    store->commands += (unsigned long long)count;
    ++store->batches;
    PyObject *result = NULL;
    if (finished < 0) goto done;
    if (error || code) {
        pt_store_error(PT_REDIS, code, message);
        goto done;
    }
    if (transaction) {
        if (executed && executed->type == REDIS_REPLY_ERROR) {
            pt_store_error(PT_REDIS, PT_STORE_RESPONSE, executed->str);
            goto done;
        }
        if (!executed || executed->type != REDIS_REPLY_ARRAY
            || executed->elements != (size_t)count) {
            pt_store_error(PT_REDIS, REDIS_ERR_PROTOCOL, "Invalid Redis transaction reply");
            goto done;
        }
        result = pt_reply_python(&executed, views, &store->received_bytes);
    } else {
        result = PyList_New(count);
        if (result)
            for (Py_ssize_t i = 0; i < count; ++i) {
                PyObject *value = pt_reply_python(&replies[i], views, &store->received_bytes);
                if (!value) { Py_CLEAR(result); break; }
                PyList_SET_ITEM(result, i, value);
            }
    }
done:
    freeReplyObject(executed);
    for (Py_ssize_t i = 0; i < count; ++i) freeReplyObject(replies[i]);
    PyMem_Free(replies);
    return result;
}
