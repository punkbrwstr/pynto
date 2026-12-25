#include "core.h"
#include "graph.h"
#include "storage.h"
#include <fenv.h>

PyObject *pt_apply(PyObject *module, PyObject *args)
{
    (void)module;
    const char *operation;
    int mode, ignore_nans = 0, ascending = 1;
    Py_ssize_t window = 2;
    double argument = 1;
    PyObject *source, *destination;
    if (!PyArg_ParseTuple(args, "siOO|npid:apply", &operation, &mode,
                          &source, &destination, &window, &ignore_nans,
                          &ascending, &argument))
        return NULL;
    int op = pt_op_parse(operation);
    if (op < 0 || mode < PT_ELEMENT || mode > PT_ROLLING) {
        PyErr_SetString(PyExc_ValueError, "Unknown native numerical operation");
        return NULL;
    }
    Py_buffer input_buffer = {0}, output_buffer = {0};
    PtArray input, output;
    if (pt_array_acquire(source, &input_buffer, &input, 0) < 0)
        return NULL;
    if (pt_array_acquire(destination, &output_buffer, &output, 1) < 0) {
        PyBuffer_Release(&input_buffer);
        return NULL;
    }
    ptrdiff_t columns = mode == PT_REDUCTION || op == PT_COV || op == PT_COR
        ? 1 : op == PT_DIV_LAST || op == PT_SUB_LAST
        ? input.columns - 1 : input.columns;
    if (output.rows != input.rows || output.columns != columns) {
        PyErr_SetString(PyExc_ValueError, "Native operation output shape mismatch");
        goto failed;
    }
    size_t size = pt_workspace_size(input.rows, input.columns);
    if (size == SIZE_MAX || size > PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Native workspace size overflow");
        goto failed;
    }
    PtColumn *inputs = PyMem_Malloc((size_t)(input.columns ? input.columns : 1)
                                    * sizeof(*inputs));
    unsigned char *scratch = PyMem_RawMalloc(size);
    if (!inputs || !scratch) {
        PyMem_Free(inputs);
        PyMem_RawFree(scratch);
        PyErr_NoMemory();
        goto failed;
    }
    for (ptrdiff_t c = 0; c < input.columns; ++c)
        inputs[c] = (PtColumn){ input.data + c * input.column_stride, input.row_stride };
    PtKernel kernel = { (PtOp)op, (PtMode)mode, window,
                        ignore_nans, ascending, argument };
    int result, errors;
    Py_BEGIN_ALLOW_THREADS
    feclearexcept(FE_ALL_EXCEPT);
    result = pt_kernel_run(kernel, inputs, input.rows, input.columns, output,
                           (PtWorkspace){ scratch, size, 0 });
    errors = fetestexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW);
    Py_END_ALLOW_THREADS
    PyMem_Free(inputs);
    PyMem_RawFree(scratch);
    PyBuffer_Release(&input_buffer);
    PyBuffer_Release(&output_buffer);
    if (result < 0) {
        PyErr_SetString(PyExc_ValueError, result == -2
                        ? "Invalid native operation window or column count"
                        : "Unsupported native operation or insufficient workspace");
        return NULL;
    }
    int flags = (errors & FE_DIVBYZERO ? 1 : 0) | (errors & FE_OVERFLOW ? 2 : 0)
        | (errors & FE_UNDERFLOW ? 4 : 0) | (errors & FE_INVALID ? 8 : 0);
    if (result > 0) flags |= 16;
    return PyLong_FromLong(flags);
failed:
    PyBuffer_Release(&input_buffer);
    PyBuffer_Release(&output_buffer);
    return NULL;
}

static PyObject *new_buffer(PyObject *module, PyObject *size)
{
    (void)module;
    Py_ssize_t bytes = PyLong_AsSsize_t(size);
    return bytes == -1 && PyErr_Occurred() ? NULL : pt_buffer_new(bytes);
}

static PyMethodDef methods[] = {
    { "build_stack", pt_build_stack, METH_VARARGS, "Build Word graphs with an iterative stack machine." },
    { "operate_word", pt_operate_word, METH_VARARGS, "Apply a built-in Word to an already selected stack." },
    { "word_quotations", pt_word_quotations, METH_VARARGS, "Read the default combinator quotations." },
    { "alphabet_label", pt_alphabet_label, METH_O, "Return a zero-based alphabetic column label." },
    { "operate_column", pt_operate_column, METH_VARARGS, "Apply a built-in Column operation to existing callback buffers." },
    { "generate", pt_generate, METH_VARARGS, "Generate deterministic values into a float64 buffer." },
    { "apply", pt_apply, METH_VARARGS, "Run a numerical kernel over float64 buffers." },
    { "buffer", new_buffer, METH_O, "Allocate an aligned, owned result buffer." },
    { NULL, NULL, 0, NULL }
};

static PyModuleDef definition = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_native",
    .m_doc = "Portable column-major evaluator kernels; no NumPy C API.",
    .m_size = -1,
    .m_methods = methods,
};

PyMODINIT_FUNC PyInit__native(void)
{
    if (PyType_Ready(&PtBufferType) < 0 || PyType_Ready(&PtGraphType) < 0)
        return NULL;
    PyObject *module = PyModule_Create(&definition);
    if (module && PyModule_AddObjectRef(module, "Graph", (PyObject *)&PtGraphType) < 0)
        Py_CLEAR(module);
    if (module && pt_storage_init(module) < 0) Py_CLEAR(module);
    if (module && pt_metadata_init(module) < 0) Py_CLEAR(module);
    if (module && pt_database_init(module) < 0) Py_CLEAR(module);
    return module;
}
