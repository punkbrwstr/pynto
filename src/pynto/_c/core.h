#ifndef PYNTO_CORE_H
#define PYNTO_CORE_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include "kernels.h"

typedef struct {
    PyObject_HEAD
    void *allocation;
    unsigned char *data;
    Py_ssize_t size;
} PtBuffer;

extern PyTypeObject PtBufferType;

PyObject *pt_buffer_new(Py_ssize_t size);
int pt_size_product(Py_ssize_t a, Py_ssize_t b, Py_ssize_t *out);
int pt_array_acquire(PyObject *object, Py_buffer *buffer, PtArray *array, int writable);
PyObject *pt_apply(PyObject *module, PyObject *args);
PyObject *pt_build_stack(PyObject *module, PyObject *args);
PyObject *pt_operate_word(PyObject *module, PyObject *args);
PyObject *pt_word_quotations(PyObject *module, PyObject *args);
PyObject *pt_alphabet_label(PyObject *module, PyObject *value);
PyObject *pt_operate_column(PyObject *module, PyObject *args);
PyObject *pt_generate(PyObject *module, PyObject *args);

#endif
