#include "storage.h"
#include <string.h>

typedef struct {
    PyObject_HEAD
    redisReply *reply;
    int readonly;
} PtReplyBuffer;

static void reply_dealloc(PtReplyBuffer *self)
{
    freeReplyObject(self->reply);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int reply_buffer(PtReplyBuffer *self, Py_buffer *view, int flags)
{
    return PyBuffer_FillInfo(view, (PyObject *)self, self->reply->str,
                              (Py_ssize_t)self->reply->len, self->readonly, flags);
}

static PyBufferProcs reply_buffers = {
    .bf_getbuffer = (getbufferproc)reply_buffer,
};

static PyTypeObject reply_type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pynto._native.StorageBuffer",
    .tp_basicsize = sizeof(PtReplyBuffer),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_dealloc = (destructor)reply_dealloc,
    .tp_as_buffer = &reply_buffers,
};

int pt_reply_writable(PyObject *owner)
{
    if (!Py_IS_TYPE(owner, &reply_type)) return 0;
    ((PtReplyBuffer *)owner)->readonly = 0;
    return 1;
}

PyObject *pt_reply_python(redisReply **slot, int views, unsigned long long *bytes)
{
    redisReply *reply = *slot;
    if (!reply) {
        pt_store_error(PT_REDIS, REDIS_ERR_PROTOCOL, "Missing storage reply");
        return NULL;
    }
    if (reply->len > PY_SSIZE_T_MAX || reply->elements > PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Storage reply is too large");
        return NULL;
    }
    switch (reply->type) {
        case REDIS_REPLY_ERROR:
            pt_store_error(PT_REDIS, PT_STORE_RESPONSE, reply->str);
            return NULL;
        case REDIS_REPLY_NIL:
            Py_RETURN_NONE;
        case REDIS_REPLY_INTEGER:
            return PyLong_FromLongLong(reply->integer);
        case REDIS_REPLY_BOOL:
            return PyBool_FromLong(reply->integer != 0);
        case REDIS_REPLY_DOUBLE:
            return PyFloat_FromDouble(reply->dval);
        case REDIS_REPLY_STRING:
        case REDIS_REPLY_VERB:
            *bytes += reply->len;
            if (views) {
                if (PyType_Ready(&reply_type) < 0) return NULL;
                PtReplyBuffer *owner = PyObject_New(PtReplyBuffer, &reply_type);
                if (!owner) return NULL;
                owner->reply = reply;
                owner->readonly = 1;
                *slot = NULL;
                return (PyObject *)owner;
            }
            return PyBytes_FromStringAndSize(reply->str, (Py_ssize_t)reply->len);
        case REDIS_REPLY_STATUS:
        case REDIS_REPLY_BIGNUM:
            return PyBytes_FromStringAndSize(reply->str, (Py_ssize_t)reply->len);
        case REDIS_REPLY_ARRAY:
        case REDIS_REPLY_MAP:
        case REDIS_REPLY_SET:
        case REDIS_REPLY_PUSH: {
            if (Py_EnterRecursiveCall(" while converting storage replies")) return NULL;
            PyObject *result = PyList_New((Py_ssize_t)reply->elements);
            if (result)
                for (size_t i = 0; i < reply->elements; ++i) {
                    PyObject *item = pt_reply_python(&reply->element[i], views, bytes);
                    if (!item) { Py_CLEAR(result); break; }
                    PyList_SET_ITEM(result, (Py_ssize_t)i, item);
                }
            Py_LeaveRecursiveCall();
            return result;
        }
        default:
            pt_store_error(PT_REDIS, REDIS_ERR_PROTOCOL, "Unsupported storage reply type");
            return NULL;
    }
}
