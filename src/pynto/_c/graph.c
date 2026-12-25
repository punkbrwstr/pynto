#include "graph.h"
#include <limits.h>

static int reserve(void **array, Py_ssize_t *capacity, Py_ssize_t needed, size_t item_size)
{
    if (needed <= *capacity) return 0;
    Py_ssize_t size = *capacity ? *capacity : 32;
    while (size < needed) {
        if (size > PY_SSIZE_T_MAX / 2) {
            PyErr_SetString(PyExc_OverflowError, "Native graph capacity overflow");
            return -1;
        }
        size *= 2;
    }
    if ((size_t)size > SIZE_MAX / item_size) {
        PyErr_SetString(PyExc_OverflowError, "Native graph size overflow");
        return -1;
    }
    void *result = PyMem_Realloc(*array, (size_t)size * item_size);
    if (!result) { PyErr_NoMemory(); return -1; }
    memset((char *)result + (size_t)*capacity * item_size, 0,
            (size_t)(size - *capacity) * item_size);
    *array = result;
    *capacity = size;
    return 0;
}

PyObject *pt_graph_binding(PtGraph *graph, const char *name)
{
    PyObject *value = PyDict_GetItemString(graph->bindings, name);
    if (!value) PyErr_Format(PyExc_RuntimeError, "Missing graph binding: %s", name);
    return value;
}

int64_t pt_graph_integer(PyObject *object, const char *name)
{
    PyObject *value = PyObject_GetAttrString(object, name);
    if (!value) return -1;
    int64_t result = PyLong_AsLongLong(value);
    Py_DECREF(value);
    return result;
}

int pt_graph_period(PyObject *periodicity)
{
    PyObject *code = PyObject_GetAttrString(periodicity, "code");
    if (!code) return -1;
    const char *text = PyUnicode_AsUTF8(code);
    int result = text && text[0] && !text[1] && pt_period_frequency(text[0])
        ? text[0] : -1;
    if (result < 0 && !PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "Unsupported periodicity");
    Py_DECREF(code);
    return result;
}

int pt_graph_range(PyObject *object, PtRange *range)
{
    range->start = pt_graph_integer(object, "start");
    range->stop = pt_graph_integer(object, "stop");
    PyObject *periodicity = PyObject_GetAttrString(object, "periodicity");
    if (!periodicity || PyErr_Occurred()) { Py_XDECREF(periodicity); return -1; }
    range->periodicity = pt_graph_period(periodicity);
    Py_DECREF(periodicity);
    if (range->periodicity < 0) return -1;
    if (range->start > range->stop || range->start < -4000000 || range->stop > 4000001) {
        PyErr_SetString(PyExc_OverflowError, "Range exceeds supported calendar bounds");
        return -1;
    }
    return 0;
}

static PyObject *period_object(PtGraph *graph, int periodicity)
{
    PyObject *periods = pt_graph_binding(graph, "periods");
    char name[] = {(char)periodicity, 0};
    PyObject *result = periods ? PyDict_GetItemString(periods, name) : NULL;
    if (!result && !PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "Unsupported periodicity");
    return result;
}

PyObject *pt_graph_range_object(PtGraph *graph, PtRange range)
{
    PyObject *class_ = pt_graph_binding(graph, "Range");
    PyObject *periodicity = period_object(graph, range.periodicity);
    return class_ && periodicity ? PyObject_CallFunction(class_, "LLO",
        (long long)range.start, (long long)range.stop, periodicity) : NULL;
}

int pt_graph_resampler(PyObject *column)
{
    PyObject *resampler = PyObject_GetAttrString(column, "resampler");
    int result = resampler ? (int)pt_graph_integer(resampler, "value") : -1;
    Py_XDECREF(resampler);
    if (!PyErr_Occurred() && (result < 1 || result > 8))
        PyErr_SetString(PyExc_ValueError, "Unsupported resampling method");
    return PyErr_Occurred() ? -1 : result;
}

static int64_t date_ordinal(PyObject *date)
{
    PyObject *value = PyObject_CallMethod(date, "toordinal", NULL);
    if (!value) return -1;
    int64_t result = PyLong_AsLongLong(value);
    Py_DECREF(value);
    return result;
}

PyObject *pt_graph_bounds_object(PtGraph *graph, PtBounds bounds)
{
    if (!bounds.valid) return Py_NewRef(Py_None);
    PyObject *fromordinal = pt_graph_binding(graph, "date_fromordinal");
    PyObject *first = fromordinal
        ? PyObject_CallFunction(fromordinal, "L", (long long)bounds.first) : NULL;
    PyObject *stop = fromordinal
        ? PyObject_CallFunction(fromordinal, "L", (long long)bounds.stop) : NULL;
    PyObject *periodicity = period_object(graph, bounds.periodicity);
    PyObject *result = first && stop && periodicity
        ? PyTuple_Pack(3, first, stop, periodicity) : NULL;
    Py_XDECREF(first); Py_XDECREF(stop);
    return result;
}

static int parse_bounds(PyObject *value, PtBounds *bounds)
{
    bounds->valid = value != Py_None;
    if (!bounds->valid) return 0;
    PyObject *sequence = PySequence_Fast(value, "Column bounds must be a triple or None");
    if (!sequence) return -1;
    if (PySequence_Fast_GET_SIZE(sequence) != 3) {
        PyErr_SetString(PyExc_ValueError, "Column bounds must contain three values");
        Py_DECREF(sequence);
        return -1;
    }
    bounds->first = date_ordinal(PySequence_Fast_GET_ITEM(sequence, 0));
    bounds->stop = date_ordinal(PySequence_Fast_GET_ITEM(sequence, 1));
    bounds->periodicity = pt_graph_period(PySequence_Fast_GET_ITEM(sequence, 2));
    Py_DECREF(sequence);
    return PyErr_Occurred() ? -1 : 0;
}

static Py_ssize_t ensure_column(PtGraph *graph, PyObject *column)
{
    PyObject *shared = PyObject_GetAttrString(column, "shared");
    if (!shared) return -1;
    PyObject *existing = PyDict_GetItemWithError(graph->column_map, shared);
    if (existing) {
        Py_ssize_t result = PyLong_AsSsize_t(existing);
        if (result >= 0 && !graph->columns[result].column)
            graph->columns[result].column = Py_NewRef(column);
        Py_DECREF(shared);
        return result;
    }
    if (PyErr_Occurred()) { Py_DECREF(shared); return -1; }
    PyObject *group = PyObject_GetAttrString(column, "group");
    PyObject *members = group ? PyObject_GetAttrString(group, "members") : NULL;
    PyObject *keys = members ? PyDict_Keys(members) : NULL;
    Py_XDECREF(members);
    if (!group || !keys) { Py_XDECREF(group); Py_XDECREF(keys); Py_DECREF(shared); return -1; }
    Py_ssize_t count = PyList_GET_SIZE(keys), node_index = graph->node_count;
    if (reserve((void **)&graph->nodes, &graph->node_capacity, node_index + 1,
                 sizeof(*graph->nodes)) < 0
        || reserve((void **)&graph->columns, &graph->column_capacity,
                    graph->column_count + count, sizeof(*graph->columns)) < 0) {
        Py_DECREF(keys); Py_DECREF(group); Py_DECREF(shared); return -1;
    }
    PtGraphNode *node = &graph->nodes[graph->node_count++];
    node->group = group;
    node->column = Py_NewRef(column);
    node->column_count = count;
    node->members = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*node->members));
    if (!node->members) { PyErr_NoMemory(); Py_DECREF(keys); Py_DECREF(shared); return -1; }
    Py_ssize_t result = -1;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *member = PyList_GET_ITEM(keys, i);
        Py_ssize_t index = graph->column_count++;
        PtGraphColumn *entry = &graph->columns[index];
        entry->shared = Py_NewRef(member);
        entry->node = node_index; entry->slot = i;
        node->members[i] = index;
        PyObject *index_object = PyLong_FromSsize_t(index);
        PyObject *slot = PyLong_FromSsize_t(i);
        int error = !index_object || !slot
            || PyDict_SetItem(graph->column_map, member, index_object) < 0
            || PyObject_SetAttrString(member, "ordinal", slot) < 0;
        Py_XDECREF(index_object); Py_XDECREF(slot);
        if (error) { Py_DECREF(keys); Py_DECREF(shared); return -1; }
        if (member == shared) {
            entry->column = Py_NewRef(column);
            result = index;
        } else {
            PyObject *columns = PyObject_GetAttrString(member, "columns");
            PyObject *iterator = columns ? PyObject_GetIter(columns) : NULL;
            Py_XDECREF(columns);
            if (!iterator) { Py_DECREF(keys); Py_DECREF(shared); return -1; }
            entry->column = PyIter_Next(iterator);
            Py_DECREF(iterator);
            if (PyErr_Occurred()) { Py_DECREF(keys); Py_DECREF(shared); return -1; }
        }
    }
    Py_DECREF(keys); Py_DECREF(shared);
    if (result < 0)
        PyErr_SetString(PyExc_ValueError, "Column is missing from its computation group");
    return result;
}

static int method_is(PtGraph *graph, PyObject *object, const char *method, const char *binding)
{
    PyObject *actual = PyObject_GetAttrString(object, method);
    PyObject *expected = pt_graph_binding(graph, binding);
    if (!actual || !expected) { Py_XDECREF(actual); return -1; }
    int result = (PyMethod_Check(actual) ? PyMethod_GET_FUNCTION(actual) : actual) == expected;
    Py_DECREF(actual);
    return result;
}

static int registered_method(PtGraph *graph, PyObject *object, const char *name)
{
    PyObject *registry = pt_graph_binding(graph, "column_methods");
    PyObject *methods = registry
        ? PyDict_GetItemWithError(registry, (PyObject *)Py_TYPE(object)) : NULL;
    PyObject *expected = methods ? PyDict_GetItemString(methods, name) : NULL;
    if (!expected) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "Missing column method binding");
        return -1;
    }
    PyObject *actual = PyObject_GetAttrString(object, name);
    if (!actual) return -1;
    int result = (PyMethod_Check(actual) ? PyMethod_GET_FUNCTION(actual) : actual) == expected;
    Py_DECREF(actual);
    return result;
}

int pt_graph_initialize_node(PtGraph *graph, Py_ssize_t index, const char *native_kind)
{
    PtGraphNode *node = &graph->nodes[index];
    PyObject *column = node->column;
    PyObject *kinds = pt_graph_binding(graph, "column_kinds");
    PyObject *kind = kinds ? PyDict_GetItemWithError(kinds, (PyObject *)Py_TYPE(column)) : NULL;
    const char *name = native_kind ? native_kind : kind ? PyUnicode_AsUTF8(kind) : "";
    if (!kinds || !name || PyErr_Occurred()) return -1;
    node->kind = node->range_kind = PN_CALLBACK;
    int default_bounds = native_kind ? 1 : method_is(graph, column, "get_bounds", "column_bounds");
    int default_range = native_kind ? 1 : method_is(graph, column, "set_input_range", "column_input_range");
    if (default_bounds < 0 || default_range < 0) return -1;
    node->bounds_kind = default_bounds ? 0 : -1;
    PyObject *saved_type = pt_graph_binding(graph, "SavedColumn");
    int is_saved = saved_type ? PyObject_IsInstance(column, saved_type) : -1;
    if (is_saved < 0) return -1;
    if (!strcmp(name, "saved") || !strcmp(name, "pandas")
        || (!native_kind && !kind && is_saved)) {
        if (PyErr_Occurred()) return -1;
        node->kind = node->range_kind = !strcmp(name, "pandas") ? PN_PANDAS : PN_SAVED;
        node->bounds_kind = !strcmp(name, "pandas")
            || method_is(graph, column, "get_bounds", "saved_bounds") == 1 ? 1 : -1;
        if (!default_range) node->range_kind = PN_CALLBACK;
        PyObject *source = PyObject_GetAttrString(column,
            node->kind == PN_PANDAS ? "pandas_range" : "md");
        if (!source || pt_graph_range(source, &node->source_range) < 0) {
            Py_XDECREF(source); return -1;
        }
        if (node->kind == PN_SAVED) {
            int default_compute = method_is(graph, column, "compute", "column_compute");
            int default_operate = method_is(graph, column, "operate", "column_operate");
            if (default_compute < 0 || default_operate < 0) { Py_DECREF(source); return -1; }
            node->custom_compute = !default_compute || !default_operate;
            node->metadata = source;
            node->data_key = PyObject_GetAttrString(source, "data_key");
            PyObject *type = PyObject_GetAttrString(source, "type_");
            PyObject *code = type ? PyObject_GetAttrString(type, "name") : NULL;
            const char *text = code ? PyUnicode_AsUTF8(code) : NULL;
            node->source_type = text ? text[0] : 0;
            Py_XDECREF(type); Py_XDECREF(code);
            if (!node->data_key || !node->source_type) return -1;
            if (node->source_type != 'F' && node->source_type != 'N' && node->source_type != 'B') {
                PyErr_SetString(PyExc_ValueError, "Unsupported saved column data type");
                return -1;
            }
        } else {
            Py_DECREF(source);
            PyObject *pandas = PyObject_GetAttrString(column, "pandas");
            PyObject *adapt = pt_graph_binding(graph, "pandas_values");
            node->pandas_owner = pandas && adapt ? PyObject_CallOneArg(adapt, pandas) : NULL;
            Py_XDECREF(pandas);
            if (!node->pandas_owner
                || pt_array_acquire(node->pandas_owner, &node->pandas_buffer, &node->pandas, 0) < 0)
                return -1;
            if (node->pandas.rows != node->source_range.stop - node->source_range.start
                || node->pandas.columns != node->column_count) {
                PyErr_SetString(PyExc_ValueError, "Pandas input shape does not match its range");
                return -1;
            }
            node->round = (int)pt_graph_integer(column, "round_");
        }
    } else if (!strcmp(name, "generator")) {
        node->kind = node->range_kind = PN_GENERATOR;
        PyObject *tag = NULL;
        tag = PyObject_GetAttrString(column, "_native_kind");
        if (!tag) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return -1;
            PyErr_Clear();
        }
        if (tag) {
            PyObject *registered = PyObject_GetAttrString(column, "_native_generator");
            if (!registered && PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
            PyObject *actual = registered ? PyObject_GetAttrString(column, "generator") : NULL;
            if (actual != registered || !registered) Py_CLEAR(tag);
            Py_XDECREF(actual); Py_XDECREF(registered);
            if (PyErr_Occurred()) { Py_XDECREF(tag); return -1; }
        }
        if (tag) {
            const char *text = PyUnicode_AsUTF8(tag);
            if (!text) { Py_DECREF(tag); return -1; }
            node->kind = !strcmp(text, "constant") ? PN_CONSTANT
                : !strcmp(text, "ordinal") ? PN_ORDINAL
                : !strcmp(text, "timestamp") ? PN_TIMESTAMP
                : !strcmp(text, "daycount") ? PN_DAYCOUNT
                : !strcmp(text, "yearfrac") ? PN_YEARFRAC
                : !strcmp(text, "random") ? PN_RANDOM : PN_GENERATOR;
            Py_DECREF(tag);
            if (node->kind == PN_CONSTANT) {
                PyObject *value = PyObject_GetAttrString(column, "_native_value");
                node->value = value ? PyFloat_AsDouble(value) : 0;
                Py_XDECREF(value);
            }
        }
    } else {
        node->kind = node->range_kind = !strcmp(name, "period") ? PN_PERIOD
            : !strcmp(name, "start") ? PN_START
            : !strcmp(name, "fillfirst") ? PN_FILLFIRST
            : !strcmp(name, "fill") ? PN_FILL
            : !strcmp(name, "ffill") ? PN_FFILL
            : !strcmp(name, "join") ? PN_JOIN
            : !strcmp(name, "rolling") ? PN_ROLLING
            : !strcmp(name, "kernel") || !strcmp(name, "reduction")
                || !strcmp(name, "coalesce") || !strcmp(name, "divlast")
                || !strcmp(name, "sublast") ? PN_KERNEL : PN_CALLBACK;
        if (node->kind == PN_PERIOD) {
            PyObject *periodicity = PyObject_GetAttrString(column, "periodicity");
            node->periodicity = periodicity ? pt_graph_period(periodicity) : -1;
            Py_XDECREF(periodicity);
            node->bounds_kind = 2;
        } else if (node->kind == PN_START) {
            PyObject *start = PyObject_GetAttrString(column, "start");
            if (!start) return -1;
            node->parameter = PyLong_Check(start) ? PyLong_AsLongLong(start) : INT64_MIN;
            Py_DECREF(start);
            node->bounds_kind = 3;
        } else if (node->kind == PN_FILLFIRST || node->kind == PN_FFILL)
            node->parameter = pt_graph_integer(column, "lookback");
        else if (node->kind == PN_FILL) {
            PyObject *value = PyObject_GetAttrString(column, "value");
            node->value = value ? PyFloat_AsDouble(value) : 0;
            Py_XDECREF(value);
        }
        if (node->kind == PN_FFILL) {
            node->leave_end = (int)pt_graph_integer(column, "leave_end");
            if (node->parameter < 0) node->kind = node->range_kind = PN_CALLBACK;
        }
        if (node->kind == PN_KERNEL || node->kind == PN_ROLLING) {
            node->kernel = (PtKernel){PT_ID, PT_ELEMENT, 2, 1, 1, 1};
            if (!strcmp(name, "coalesce")) {
                node->kernel.op = PT_COALESCE; node->kernel.mode = PT_REDUCTION;
            } else if (!strcmp(name, "divlast") || !strcmp(name, "sublast"))
                node->kernel.op = !strcmp(name, "divlast") ? PT_DIV_LAST : PT_SUB_LAST;
            else {
                PyObject *operation = PyObject_GetAttrString(column, "operation");
                PyObject *kernel_type = pt_graph_binding(graph, "Kernel");
                if (!operation || !kernel_type) { Py_XDECREF(operation); return -1; }
                if ((PyObject *)Py_TYPE(operation) != kernel_type) node->kind = PN_CALLBACK;
                else {
                    PyObject *spec = PyObject_GetAttrString(operation, "spec");
                    const char *op; int mode, ignore_nans; double argument;
                    if (!spec || !PyArg_ParseTuple(spec, "siid", &op, &mode, &ignore_nans, &argument)) {
                        Py_XDECREF(spec); Py_DECREF(operation); return -1;
                    }
                    int code = pt_op_parse(op);
                    node->kernel = (PtKernel){(PtOp)code, (PtMode)mode, 2, ignore_nans, 1, argument};
                    Py_DECREF(spec);
                    if (code < 0) {
                        PyErr_SetString(PyExc_ValueError, "Unknown native kernel descriptor");
                        Py_DECREF(operation); return -1;
                    }
                }
                Py_DECREF(operation);
            }
            if (!strcmp(name, "reduction"))
                node->kernel.ignore_nans = (int)pt_graph_integer(column, "ignore_nans");
            if (!strcmp(name, "kernel"))
                node->kernel.ascending = (int)pt_graph_integer(column, "ascending");
            if (node->range_kind == PN_ROLLING) {
                node->kernel.window = (ptrdiff_t)pt_graph_integer(column, "window");
                if (node->kernel.window < 1 || node->kernel.window > PY_SSIZE_T_MAX / 2) {
                    PyErr_SetString(PyExc_ValueError, "Invalid rolling window");
                    return -1;
                }
                node->parameter = node->kernel.window * 5 / 4;
                if (node->parameter < 5) node->parameter = 5;
            }
        }
    }
    if (kind && !native_kind) {
        int compute = registered_method(graph, column, "compute");
        int operate = registered_method(graph, column, "operate");
        int bounds = registered_method(graph, column, "get_bounds");
        int range = registered_method(graph, column, "set_input_range");
        if (compute < 0 || operate < 0 || bounds < 0 || range < 0) return -1;
        if (!compute || !operate) {
            if (node->kind == PN_SAVED) node->custom_compute = 1;
            else node->kind = PN_CALLBACK;
        }
        if (!bounds) node->bounds_kind = -1;
        if (!range || !bounds) {
            node->range_kind = PN_CALLBACK;
            if (node->kind != PN_SAVED) node->kind = PN_CALLBACK;
        }
    }
    if (node->range_kind == PN_CALLBACK && default_range) node->range_kind = PN_KERNEL;
    return PyErr_Occurred() ? -1 : 0;
}

static int extend_graph(PtGraph *graph, Py_ssize_t first_column, Py_ssize_t first_node)
{
    for (Py_ssize_t i = first_column; i < graph->column_count; ++i) {
        PyObject *inputs = PyObject_GetAttrString(graph->columns[i].shared, "open_inputs");
        PyObject *sequence = inputs ? PySequence_Fast(inputs, "Column inputs must be a sequence") : NULL;
        Py_XDECREF(inputs);
        if (!sequence) return -1;
        Py_ssize_t length = PySequence_Fast_GET_SIZE(sequence);
        PtGraphEdge *edges = PyMem_Calloc((size_t)(length ? length : 1), sizeof(*edges));
        if (!edges) { Py_DECREF(sequence); PyErr_NoMemory(); return -1; }
        graph->columns[i].inputs = edges;
        graph->columns[i].input_count = length;
        for (Py_ssize_t j = 0; j < length; ++j) {
            PyObject *column = PySequence_Fast_GET_ITEM(sequence, j);
            edges[j].column = Py_NewRef(column);
            edges[j].column_index = ensure_column(graph, column);
            edges[j].resampler = pt_graph_resampler(column);
            if (edges[j].column_index < 0 || edges[j].resampler < 0) {
                Py_DECREF(sequence); return -1;
            }
        }
        Py_DECREF(sequence);
    }
    for (Py_ssize_t i = first_node; i < graph->node_count; ++i)
        if (pt_graph_initialize_node(graph, i, NULL) < 0) return -1;
    return 0;
}

static int collect_graph(PtGraph *graph)
{
    Py_ssize_t count = PyList_GET_SIZE(graph->stack);
    for (Py_ssize_t i = 0; i < count; ++i)
        if (ensure_column(graph, PyList_GET_ITEM(graph->stack, i)) < 0) return -1;
    return extend_graph(graph, 0, 0);
}

static int date_parameter(PtGraph *graph, PyObject *column, const char *name,
                           int periodicity, int64_t *ordinal)
{
    PyObject *value = PyObject_GetAttrString(column, name);
    PyObject *period = period_object(graph, periodicity);
    PyObject *indexed = value && period ? PyObject_GetItem(period, value) : NULL;
    Py_XDECREF(value);
    if (!indexed) return -1;
    *ordinal = pt_graph_integer(indexed, "ordinal");
    Py_DECREF(indexed);
    return PyErr_Occurred() ? -1 : 0;
}

static int calculate_bounds(PtGraph *graph, Py_ssize_t index)
{
    PtGraphColumn *column = &graph->columns[index];
    PtGraphNode *node = &graph->nodes[column->node];
    PtBounds bounds = {0};
    for (Py_ssize_t i = column->input_count; i-- > 0;) {
        PtBounds input = graph->columns[column->inputs[i].column_index].bounds;
        if (!input.valid) continue;
        if (!bounds.valid) bounds = input;
        else {
            if (input.first < bounds.first) bounds.first = input.first;
            if (input.stop > bounds.stop) bounds.stop = input.stop;
            bounds.periodicity = input.periodicity;
        }
    }
    if (node->bounds_kind == 1) {
        PtRange range = node->source_range;
        bounds.valid = 1; bounds.periodicity = range.periodicity;
        if (pt_period_end(range.periodicity, range.start, &bounds.first) < 0
            || pt_period_end(range.periodicity, range.stop, &bounds.stop) < 0) {
            PyErr_SetString(PyExc_OverflowError, "Source bounds exceed supported calendar");
            return -1;
        }
    } else if (node->bounds_kind == 2 && bounds.valid)
        bounds.periodicity = node->periodicity;
    else if (node->bounds_kind == 3 && bounds.valid && node->parameter == INT64_MIN) {
        int64_t ordinal;
        if (date_parameter(graph, node->column, "start", bounds.periodicity, &ordinal) < 0
            || pt_period_end(bounds.periodicity, ordinal, &bounds.first) < 0) return -1;
    } else if (node->bounds_kind < 0) {
        PyObject *callback = pt_graph_binding(graph, "bounds_callback");
        PyObject *upstream = PyDict_New();
        if (!upstream) return -1;
        for (Py_ssize_t i = 0; i < column->input_count; ++i) {
            PtGraphColumn *input = &graph->columns[column->inputs[i].column_index];
            PyObject *value = pt_graph_bounds_object(graph, input->bounds);
            int error = !value || PyDict_SetItem(upstream, input->shared, value) < 0;
            Py_XDECREF(value);
            if (error) { Py_DECREF(upstream); return -1; }
        }
        PyObject *value = callback ? PyObject_CallFunctionObjArgs(callback,
            column->column ? column->column : node->column, upstream, NULL) : NULL;
        Py_DECREF(upstream);
        if (!value) return -1;
        int result = parse_bounds(value, &bounds);
        Py_DECREF(value);
        if (result < 0) return -1;
    }
    column->bounds = bounds;
    column->bounds_state = 2;
    return 0;
}

typedef struct { Py_ssize_t index, next; } Traversal;

static int infer_bounds(PtGraph *graph)
{
    Traversal *work = PyMem_Calloc((size_t)(graph->column_count + 1), sizeof(*work));
    if (!work) { PyErr_NoMemory(); return -1; }
    for (Py_ssize_t start = 0; start < graph->column_count; ++start) {
        if (graph->columns[start].bounds_state == 2) continue;
        Py_ssize_t size = 1;
        work[0] = (Traversal){start, 0};
        graph->columns[start].bounds_state = 1;
        while (size) {
            Traversal *frame = &work[size - 1];
            PtGraphColumn *column = &graph->columns[frame->index];
            if (frame->next < column->input_count) {
                Py_ssize_t dependency = column->inputs[frame->next++].column_index;
                int state = graph->columns[dependency].bounds_state;
                if (state == 1) {
                    PyErr_SetString(PyExc_ValueError, "Cycle in column dependency graph");
                    PyMem_Free(work); return -1;
                }
                if (!state) {
                    graph->columns[dependency].bounds_state = 1;
                    work[size++] = (Traversal){dependency, 0};
                }
            } else {
                if (calculate_bounds(graph, frame->index) < 0) { PyMem_Free(work); return -1; }
                --size;
            }
        }
    }
    PyMem_Free(work);
    return 0;
}

static PyObject *graph_bounds(PtGraph *graph, PyObject *unused)
{
    (void)unused;
    if (!graph->stack) {
        PyErr_SetString(PyExc_RuntimeError, "Native graph has been cleared");
        return NULL;
    }
    PtBounds bounds = {0};
    for (Py_ssize_t i = PyList_GET_SIZE(graph->stack); i-- > 0;) {
        PyObject *shared = PyObject_GetAttrString(PyList_GET_ITEM(graph->stack, i), "shared");
        PyObject *index = shared ? PyDict_GetItemWithError(graph->column_map, shared) : NULL;
        Py_XDECREF(shared);
        if (!index) return NULL;
        PtBounds upstream = graph->columns[PyLong_AsSsize_t(index)].bounds;
        if (!upstream.valid) continue;
        if (!bounds.valid) bounds = upstream;
        else {
            if (upstream.first < bounds.first) bounds.first = upstream.first;
            if (upstream.stop > bounds.stop) bounds.stop = upstream.stop;
            bounds.periodicity = upstream.periodicity;
        }
    }
    return pt_graph_bounds_object(graph, bounds);
}

static Py_ssize_t ensure_task(PtGraph *graph, Py_ssize_t node, PtRange range, int resampler)
{
    PyObject *key = Py_BuildValue("(nLLii)", node,
        (long long)range.start, (long long)range.stop, range.periodicity, resampler);
    if (!key) return -1;
    PyObject *existing = PyDict_GetItemWithError(graph->task_map, key);
    if (existing) {
        Py_ssize_t result = PyLong_AsSsize_t(existing);
        Py_DECREF(key);
        return result;
    }
    if (PyErr_Occurred()
        || reserve((void **)&graph->tasks, &graph->task_capacity, graph->task_count + 1,
                    sizeof(*graph->tasks)) < 0) { Py_DECREF(key); return -1; }
    Py_ssize_t index = graph->task_count++;
    PtTask *task = &graph->tasks[index];
    task->node = node; task->range = range; task->resampler = resampler;
    task->request = -1; task->position = task->last_use = -1;
    PyObject *value = PyLong_FromSsize_t(index);
    int error = !value || PyDict_SetItem(graph->task_map, key, value) < 0;
    Py_XDECREF(value); Py_DECREF(key);
    return error ? -1 : index;
}

static int prepare_task(PtGraph *graph, Py_ssize_t index)
{
    PtTask *task = &graph->tasks[index];
    PtGraphNode *node = &graph->nodes[task->node];
    PtRange range = task->range, input_range = range;
    Py_ssize_t count = 0;
    for (Py_ssize_t i = 0; i < node->column_count; ++i)
        count += graph->columns[node->members[i]].input_count;
    PtDependency *dependencies = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*dependencies));
    if (!dependencies) { PyErr_NoMemory(); return -1; }
    task->dependencies = dependencies;
    task->dependency_count = count;
    task->prepared = 1;
    if (node->range_kind == PN_PERIOD) {
        if (pt_range_change(range, node->periodicity, &input_range) < 0) goto calendar_error;
    } else if (node->range_kind == PN_START) {
        int64_t offset = node->parameter;
        if (offset == INT64_MIN) {
            int64_t start;
            if (date_parameter(graph, node->column, "start", range.periodicity, &start) < 0)
                return -1;
            offset = start - range.start;
        }
        if (offset < -8000000 || offset > 8000000) goto calendar_error;
        input_range.start += offset;
        task->offset_rows = offset;
    } else if (node->range_kind == PN_ROLLING || node->range_kind == PN_FILLFIRST
               || node->range_kind == PN_FFILL) {
        int64_t lookback = node->parameter;
        if (node->range_kind == PN_FILLFIRST && lookback < 0) lookback = -lookback;
        if (lookback < -8000000 || lookback > 8000000) goto calendar_error;
        input_range.start -= lookback;
        task->offset_rows = lookback;
    }
    if (input_range.start > input_range.stop || input_range.start < -4000000
        || input_range.stop > 4000001) goto calendar_error;
    int64_t cutover = 0;
    if (node->range_kind == PN_JOIN
        && date_parameter(graph, node->column, "date", range.periodicity, &cutover) < 0)
        return -1;
    PyObject *custom_ranges = NULL;
    if (node->range_kind == PN_CALLBACK) {
        PyObject *inputs = PyList_New(count);
        PyObject *copy = pt_graph_binding(graph, "copy");
        if (!inputs || !copy) { Py_XDECREF(inputs); return -1; }
        Py_ssize_t position = 0;
        for (Py_ssize_t i = 0; i < node->column_count; ++i) {
            PtGraphColumn *member = &graph->columns[node->members[i]];
            for (Py_ssize_t j = 0; j < member->input_count; ++j) {
                PyObject *column = PyObject_CallOneArg(copy, member->inputs[j].column);
                if (!column) { Py_DECREF(inputs); return -1; }
                PyList_SET_ITEM(inputs, position++, column);
            }
        }
        PyObject *range_object = pt_graph_range_object(graph, range);
        PyObject *callback = pt_graph_binding(graph, "input_ranges");
        custom_ranges = range_object && callback
            ? PyObject_CallFunctionObjArgs(callback, node->column, range_object, inputs, NULL) : NULL;
        Py_XDECREF(range_object);
        if (!custom_ranges) { Py_DECREF(inputs); return -1; }
        task->callback_inputs = inputs;
        if (!PyList_Check(custom_ranges)
            || PyList_GET_SIZE(custom_ranges) != PyList_GET_SIZE(inputs)) {
            PyErr_SetString(PyExc_ValueError, "Custom range hook returned incompatible input ranges");
            Py_DECREF(custom_ranges); return -1;
        }
        Py_ssize_t custom_count = PyList_GET_SIZE(inputs);
        if (custom_count != count) {
            PtDependency *replacement = PyMem_Calloc((size_t)(custom_count ? custom_count : 1),
                                                     sizeof(*replacement));
            if (!replacement) { Py_DECREF(custom_ranges); PyErr_NoMemory(); return -1; }
            PyMem_Free(dependencies);
            task->dependencies = dependencies = replacement;
            task->dependency_count = count = custom_count;
        }
        Py_ssize_t first_column = graph->column_count, first_node = graph->node_count;
        for (Py_ssize_t i = 0; i < count; ++i)
            if (ensure_column(graph, PyList_GET_ITEM(inputs, i)) < 0) {
                Py_DECREF(custom_ranges); return -1;
            }
        if (extend_graph(graph, first_column, first_node) < 0) {
            Py_DECREF(custom_ranges); return -1;
        }
        for (Py_ssize_t i = 0; i < count; ++i) {
            PyObject *column = PyList_GET_ITEM(inputs, i);
            Py_ssize_t column_index = ensure_column(graph, column);
            if (column_index < 0) { Py_DECREF(custom_ranges); return -1; }
            PtGraphColumn *input = &graph->columns[column_index];
            PtDependency *dependency = &dependencies[i];
            dependency->column = Py_NewRef(column);
            dependency->slot = input->slot;
            dependency->resampler = pt_graph_resampler(column);
            PyObject *custom = PyList_GET_ITEM(custom_ranges, i);
            dependency->active = custom != Py_None;
            if (dependency->resampler < 0
                || (dependency->active && pt_graph_range(custom, &dependency->range) < 0)) {
                Py_DECREF(custom_ranges); return -1;
            }
            dependency->task = dependency->active
                ? ensure_task(graph, input->node, dependency->range, dependency->resampler) : -1;
            if (dependency->active && dependency->task < 0) {
                Py_DECREF(custom_ranges); return -1;
            }
        }
        Py_DECREF(custom_ranges);
        return 0;
    }
    Py_ssize_t position = 0;
    for (Py_ssize_t i = 0; i < node->column_count; ++i) {
        PtGraphColumn *member = &graph->columns[node->members[i]];
        for (Py_ssize_t j = 0; j < member->input_count; ++j, ++position) {
            PtGraphEdge *edge = &member->inputs[j];
            PtDependency *dependency = &dependencies[position];
            PtGraphColumn *input = &graph->columns[edge->column_index];
            dependency->range = input_range;
            dependency->column = Py_NewRef(edge->column);
            dependency->resampler = edge->resampler;
            dependency->slot = input->slot;
            dependency->active = 1;
            if (node->range_kind == PN_JOIN) {
                if (range.stop <= cutover) dependency->active = position == 0;
                else if (range.start >= cutover) dependency->active = position == count - 1;
                else if (position == 0) dependency->range.stop = cutover;
                else if (position == 1) dependency->range.start = cutover;
                else dependency->active = 0;
            }
            if (dependency->active) {
                dependency->task = ensure_task(graph, input->node,
                    dependency->range, dependency->resampler);
                if (dependency->task < 0) { Py_XDECREF(custom_ranges); return -1; }
            } else dependency->task = -1;
        }
    }
    Py_XDECREF(custom_ranges);
    return 0;
calendar_error:
    PyErr_SetString(PyExc_ValueError, "Input range exceeds supported calendar bounds");
    return -1;
}

int pt_graph_specialize(PtGraph *graph, PtRange range)
{
    Py_ssize_t roots = PyList_GET_SIZE(graph->stack);
    graph->range = range;
    graph->roots = PyMem_Calloc((size_t)(roots ? roots : 1), sizeof(*graph->roots));
    graph->root_slots = PyMem_Calloc((size_t)(roots ? roots : 1), sizeof(*graph->root_slots));
    if (!graph->roots || !graph->root_slots) { PyErr_NoMemory(); return -1; }
    for (Py_ssize_t i = 0; i < roots; ++i) {
        PyObject *column = PyList_GET_ITEM(graph->stack, i);
        PyObject *shared = PyObject_GetAttrString(column, "shared");
        PyObject *index = shared ? PyDict_GetItemWithError(graph->column_map, shared) : NULL;
        Py_XDECREF(shared);
        if (!index) return -1;
        PtGraphColumn *entry = &graph->columns[PyLong_AsSsize_t(index)];
        int resampler = pt_graph_resampler(column);
        if (resampler < 0) return -1;
        graph->roots[i] = ensure_task(graph, entry->node, range, resampler);
        graph->root_slots[i] = entry->slot;
        if (graph->roots[i] < 0) return -1;
    }
    Traversal *work = NULL;
    Py_ssize_t capacity = 0, schedule_capacity = 0;
    for (Py_ssize_t root = 0; root < roots; ++root) {
        Py_ssize_t start = graph->roots[root], size = 0;
        if (graph->tasks[start].state == 2) continue;
        if (reserve((void **)&work, &capacity, 1, sizeof(*work)) < 0) goto failed;
        work[size++] = (Traversal){start, 0};
        graph->tasks[start].state = 1;
        while (size) {
            Py_ssize_t index = work[size - 1].index;
            if (!graph->tasks[index].prepared && prepare_task(graph, index) < 0) goto failed;
            PtTask *task = &graph->tasks[index];
            if (work[size - 1].next < task->dependency_count) {
                PtDependency dependency = task->dependencies[work[size - 1].next++];
                if (!dependency.active) continue;
                int state = graph->tasks[dependency.task].state;
                if (state == 1) {
                    PyErr_SetString(PyExc_ValueError, "Cycle in specialized column graph");
                    goto failed;
                }
                if (!state) {
                    if (reserve((void **)&work, &capacity, size + 1, sizeof(*work)) < 0)
                        goto failed;
                    graph->tasks[dependency.task].state = 1;
                    work[size++] = (Traversal){dependency.task, 0};
                }
            } else {
                if (reserve((void **)&graph->schedule, &schedule_capacity,
                            graph->schedule_count + 1, sizeof(*graph->schedule)) < 0) goto failed;
                task->position = graph->schedule_count;
                task->last_use = graph->schedule_count;
                task->state = 2;
                graph->schedule[graph->schedule_count++] = index;
                --size;
            }
        }
    }
    PyMem_Free(work);
    return 0;
failed:
    PyMem_Free(work);
    return -1;
}

static int graph_traverse(PtGraph *graph, visitproc visit, void *arg)
{
    Py_VISIT(graph->stack); Py_VISIT(graph->bindings);
    Py_VISIT(graph->column_map); Py_VISIT(graph->node_map); Py_VISIT(graph->task_map);
    Py_VISIT(graph->scratch_owner); Py_VISIT(graph->result_owner); Py_VISIT(graph->stats);
    for (Py_ssize_t i = 0; i < graph->column_count; ++i) {
        PtGraphColumn *column = &graph->columns[i];
        Py_VISIT(column->shared); Py_VISIT(column->column);
        for (Py_ssize_t j = 0; j < column->input_count; ++j) Py_VISIT(column->inputs[j].column);
    }
    for (Py_ssize_t i = 0; i < graph->node_count; ++i) {
        PtGraphNode *node = &graph->nodes[i];
        Py_VISIT(node->group); Py_VISIT(node->column); Py_VISIT(node->metadata);
        Py_VISIT(node->data_key); Py_VISIT(node->pandas_owner); Py_VISIT(node->pandas_buffer.obj);
    }
    for (Py_ssize_t i = 0; i < graph->task_count; ++i) {
        PtTask *task = &graph->tasks[i];
        Py_VISIT(task->owner); Py_VISIT(task->array); Py_VISIT(task->range_object);
        Py_VISIT(task->callback_inputs);
        Py_VISIT(task->external_buffer.obj);
        for (Py_ssize_t j = 0; j < task->dependency_count; ++j)
            Py_VISIT(task->dependencies[j].column);
    }
    for (Py_ssize_t i = 0; i < graph->request_count; ++i) {
        PtSourceRequest *request = &graph->requests[i];
        Py_VISIT(request->key); Py_VISIT(request->metadata); Py_VISIT(request->payload);
        Py_VISIT(request->buffer.obj);
    }
    return 0;
}

static int graph_clear(PtGraph *graph)
{
    PtGraphColumn *columns = graph->columns;
    PtGraphNode *nodes = graph->nodes;
    PtTask *tasks = graph->tasks;
    PtSourceRequest *requests = graph->requests;
    Py_ssize_t column_count = graph->column_count, node_count = graph->node_count;
    Py_ssize_t task_count = graph->task_count, request_count = graph->request_count;
    graph->columns = NULL; graph->column_count = 0;
    graph->nodes = NULL; graph->node_count = 0;
    graph->tasks = NULL; graph->task_count = 0;
    graph->requests = NULL; graph->request_count = 0;
    Py_CLEAR(graph->stack); Py_CLEAR(graph->bindings);
    Py_CLEAR(graph->column_map); Py_CLEAR(graph->node_map); Py_CLEAR(graph->task_map);
    Py_CLEAR(graph->scratch_owner); Py_CLEAR(graph->result_owner); Py_CLEAR(graph->stats);
    for (Py_ssize_t i = 0; i < column_count; ++i) {
        PtGraphColumn *column = &columns[i];
        Py_XDECREF(column->shared); Py_XDECREF(column->column);
        for (Py_ssize_t j = 0; j < column->input_count; ++j) Py_XDECREF(column->inputs[j].column);
        PyMem_Free(column->inputs);
    }
    for (Py_ssize_t i = 0; i < node_count; ++i) {
        PtGraphNode *node = &nodes[i];
        Py_XDECREF(node->group); Py_XDECREF(node->column); Py_XDECREF(node->metadata);
        Py_XDECREF(node->data_key); Py_XDECREF(node->pandas_owner);
        if (node->pandas_buffer.obj) PyBuffer_Release(&node->pandas_buffer);
        PyMem_Free(node->members);
    }
    for (Py_ssize_t i = 0; i < task_count; ++i) {
        PtTask *task = &tasks[i];
        Py_XDECREF(task->owner); Py_XDECREF(task->array); Py_XDECREF(task->range_object);
        Py_XDECREF(task->callback_inputs);
        if (task->external_buffer.obj) PyBuffer_Release(&task->external_buffer);
        for (Py_ssize_t j = 0; j < task->dependency_count; ++j)
            Py_XDECREF(task->dependencies[j].column);
        PyMem_Free(task->dependencies);
    }
    for (Py_ssize_t i = 0; i < request_count; ++i) {
        PtSourceRequest *request = &requests[i];
        Py_XDECREF(request->key); Py_XDECREF(request->metadata); Py_XDECREF(request->payload);
        if (request->buffer.obj) PyBuffer_Release(&request->buffer);
    }
    PyMem_Free(columns); PyMem_Free(nodes); PyMem_Free(tasks); PyMem_Free(requests);
    PyMem_Free(graph->schedule); graph->schedule = NULL;
    PyMem_Free(graph->roots); graph->roots = NULL;
    PyMem_Free(graph->root_slots); graph->root_slots = NULL;
    return 0;
}

static void graph_dealloc(PtGraph *graph)
{
    PyObject_GC_UnTrack(graph);
    graph_clear(graph);
    Py_TYPE(graph)->tp_free((PyObject *)graph);
}

static PyObject *graph_new(PyTypeObject *type, PyObject *args, PyObject *kwargs)
{
    (void)kwargs;
    PyObject *stack, *bindings;
    if (!PyArg_ParseTuple(args, "O!O!:Graph", &PyList_Type, &stack, &PyDict_Type, &bindings))
        return NULL;
    PtGraph *graph = (PtGraph *)type->tp_alloc(type, 0);
    if (!graph) return NULL;
    graph->stack = PyList_GetSlice(stack, 0, PyList_GET_SIZE(stack));
    graph->bindings = Py_NewRef(bindings);
    graph->column_map = PyDict_New(); graph->node_map = PyDict_New();
    graph->task_map = PyDict_New(); graph->stats = PyDict_New();
    if (!graph->stack || !graph->column_map || !graph->node_map || !graph->task_map || !graph->stats
        || collect_graph(graph) < 0 || infer_bounds(graph) < 0) {
        Py_DECREF(graph);
        return NULL;
    }
    return (PyObject *)graph;
}

static PyObject *graph_evaluate(PtGraph *graph, PyObject *range_object)
{
    if (!graph->stack || graph->executed) {
        PyErr_SetString(PyExc_RuntimeError, "Native graph evaluations are single-use");
        return NULL;
    }
    graph->executed = 1;
    double started = pt_graph_clock(graph);
    if (PyErr_Occurred()) return NULL;
    PtRange range;
    if (pt_graph_range(range_object, &range) < 0
        || pt_graph_specialize(graph, range) < 0) return NULL;
    double planned = pt_graph_clock(graph);
    if (PyErr_Occurred() || pt_graph_allocate(graph) < 0) return NULL;
    double allocated = pt_graph_clock(graph);
    if (PyErr_Occurred() || pt_graph_execute(graph) < 0
        || pt_graph_stat_seconds(graph, "plan_seconds", planned - started) < 0
        || pt_graph_stat_seconds(graph, "allocation_seconds", allocated - planned) < 0)
        return NULL;
    Py_ssize_t columns = PyList_GET_SIZE(graph->stack);
    PtArray output = {(char *)((PtBuffer *)graph->result_owner)->data,
        range.stop - range.start, columns, sizeof(double),
        (range.stop - range.start) * (Py_ssize_t)sizeof(double)};
    PyObject *array = pt_graph_array(graph, graph->result_owner, output, 0);
    if (!array) return NULL;
    PyObject *result = PyTuple_Pack(2, array, graph->stats);
    Py_DECREF(array);
    return result;
}

static PyMethodDef graph_methods[] = {
    {"bounds", (PyCFunction)graph_bounds, METH_NOARGS, "Infer bounds without recursive traversal."},
    {"evaluate", (PyCFunction)graph_evaluate, METH_O, "Plan and run a range-specialized schedule."},
    {NULL, NULL, 0, NULL}
};

PyTypeObject PtGraphType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pynto._native.Graph",
    .tp_basicsize = sizeof(PtGraph),
    .tp_dealloc = (destructor)graph_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse = (traverseproc)graph_traverse,
    .tp_clear = (inquiry)graph_clear,
    .tp_methods = graph_methods,
    .tp_new = graph_new,
};
