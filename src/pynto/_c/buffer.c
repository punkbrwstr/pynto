#include "core.h"
#include <limits.h>

int pt_size_product(Py_ssize_t a, Py_ssize_t b, Py_ssize_t *out)
{
    if (a < 0 || b < 0 || (b && a > PY_SSIZE_T_MAX / b)) {
        PyErr_SetString(PyExc_OverflowError, "Native column storage size overflow");
        return -1;
    }
    *out = a * b;
    return 0;
}

static void buffer_dealloc(PtBuffer *self)
{
    PyMem_RawFree(self->allocation);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int buffer_getbuffer(PyObject *self, Py_buffer *view, int flags)
{
    PtBuffer *buffer = (PtBuffer *)self;
    return PyBuffer_FillInfo(view, self, buffer->data, buffer->size, 0, flags);
}

static PyBufferProcs buffer_protocol = {
    .bf_getbuffer = buffer_getbuffer,
};

PyTypeObject PtBufferType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pynto._native.Buffer",
    .tp_basicsize = sizeof(PtBuffer),
    .tp_dealloc = (destructor)buffer_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_as_buffer = &buffer_protocol,
};

PyObject *pt_buffer_new(Py_ssize_t size)
{
    if (size < 0 || size > PY_SSIZE_T_MAX - 63) {
        PyErr_SetString(PyExc_OverflowError, "Native buffer size overflow");
        return NULL;
    }
    PtBuffer *self = PyObject_New(PtBuffer, &PtBufferType);
    if (!self)
        return NULL;
    self->size = size;
    self->allocation = PyMem_RawMalloc((size_t)size + 63);
    if (!self->allocation) {
        PyObject_Del(self);
        return PyErr_NoMemory();
    }
    self->data = (unsigned char *)(((uintptr_t)self->allocation + 63) & ~(uintptr_t)63);
    return (PyObject *)self;
}

int pt_array_acquire(PyObject *object, Py_buffer *buffer, PtArray *array, int writable)
{
    memset(array, 0, sizeof(*array));
    int flags = PyBUF_FORMAT | PyBUF_STRIDES;
    if (writable)
        flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(object, buffer, flags) < 0)
        return -1;
    const char *format = buffer->format;
    if (format && (*format == '@' || *format == '='))
        ++format;
    if (!format || strcmp(format, "d") || buffer->itemsize != sizeof(double)
        || buffer->ndim < 1 || buffer->ndim > 2 || buffer->suboffsets) {
        PyBuffer_Release(buffer);
        memset(buffer, 0, sizeof(*buffer));
        PyErr_SetString(PyExc_TypeError,
                        "Expected a one- or two-dimensional native float64 buffer");
        return -1;
    }
    array->data = buffer->buf;
    array->rows = buffer->shape[0];
    array->columns = buffer->ndim == 2 ? buffer->shape[1] : 1;
    array->row_stride = buffer->strides[0];
    array->column_stride = buffer->ndim == 2 ? buffer->strides[1] : 0;
    return 0;
}
