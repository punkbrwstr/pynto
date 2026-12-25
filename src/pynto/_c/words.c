#include "core.h"
#include <stdlib.h>

typedef struct {
    int run;
    PyObject *value, *stack;
} WordAction;

typedef struct {
    WordAction *items;
    Py_ssize_t size, capacity;
    PyObject *bindings, *metadata;
} WordBuilder;

static int push_action(WordBuilder *builder, int run, PyObject *value, PyObject *stack)
{
    if (run && value == Py_None) return 0;
    if (builder->size == builder->capacity) {
        if (builder->capacity > PY_SSIZE_T_MAX / 2) {
            PyErr_SetString(PyExc_OverflowError, "Word execution stack overflow");
            return -1;
        }
        Py_ssize_t capacity = builder->capacity ? builder->capacity * 2 : 32;
        if (capacity < builder->capacity
            || (size_t)capacity > SIZE_MAX / sizeof(WordAction)) {
            PyErr_SetString(PyExc_OverflowError, "Word execution stack overflow");
            return -1;
        }
        WordAction *items = PyMem_Realloc(builder->items,
                                          (size_t)capacity * sizeof(*items));
        if (!items) { PyErr_NoMemory(); return -1; }
        builder->items = items;
        builder->capacity = capacity;
    }
    builder->items[builder->size++] = (WordAction){
        run, Py_NewRef(value), Py_NewRef(stack)
    };
    return 0;
}

static PyObject *binding(WordBuilder *builder, const char *name)
{
    PyObject *value = PyDict_GetItemString(builder->bindings, name);
    if (!value) PyErr_Format(PyExc_RuntimeError, "Missing native binding: %s", name);
    return value;
}

static int truth_attr(PyObject *object, const char *name)
{
    PyObject *value = PyObject_GetAttrString(object, name);
    if (!value) return -1;
    int result = PyObject_IsTrue(value);
    Py_DECREF(value);
    return result;
}

static Py_ssize_t integer_attr(PyObject *object, const char *name)
{
    PyObject *value = PyObject_GetAttrString(object, name);
    if (!value) return -1;
    Py_ssize_t result = PyLong_AsSsize_t(value);
    Py_DECREF(value);
    return result;
}

static int set_attr_from(PyObject *destination, const char *name,
                         PyObject *source, const char *source_name)
{
    PyObject *value = PyObject_GetAttrString(source, source_name);
    if (!value) return -1;
    int result = PyObject_SetAttrString(destination, name, value);
    Py_DECREF(value);
    return result;
}

static int list_extend(PyObject *destination, PyObject *source)
{
    return PyList_SetSlice(destination, PyList_GET_SIZE(destination),
                           PyList_GET_SIZE(destination), source);
}

static PyObject *copy_column(WordBuilder *builder, PyObject *column)
{
    PyObject *copy = binding(builder, "copy");
    return copy ? PyObject_CallOneArg(copy, column) : NULL;
}

static PyObject *head(PyObject *word)
{
    PyObject *current = Py_NewRef(word);
    while (current != Py_None) {
        PyObject *previous = PyObject_GetAttrString(current, "prev");
        if (!previous) { Py_DECREF(current); return NULL; }
        if (previous == Py_None) { Py_DECREF(previous); return current; }
        Py_SETREF(current, previous);
    }
    return current;
}

static PyObject *select_columns(WordBuilder *builder, PyObject *word, PyObject *stack)
{
    Py_ssize_t size = PyList_GET_SIZE(stack);
    PyObject *selected = PyList_New(0), *indices = PyList_New(0);
    PyObject *filters = PyObject_GetAttrString(word, "filters");
    unsigned char *seen = PyMem_Calloc((size_t)(size ? size : 1), 1);
    unsigned char *removed = PyMem_Calloc((size_t)(size ? size : 1), 1);
    if (!selected || !indices || !filters || !seen || !removed) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        goto failed;
    }
    int has_filters = PyObject_IsTrue(filters);
    if (has_filters < 0) goto failed;
    if (has_filters) {
        PyObject *compile = binding(builder, "compile");
        if (!compile) goto failed;
        Py_ssize_t count = PySequence_Size(filters);
        if (count < 0) goto failed;
        for (Py_ssize_t f = 0; f < count; ++f) {
            PyObject *filter = PySequence_GetItem(filters, f);
            PyObject *pattern = filter ? PyObject_CallOneArg(compile, filter) : NULL;
            Py_XDECREF(filter);
            if (!pattern) goto failed;
            for (Py_ssize_t i = 0; i < size; ++i) {
                PyObject *header = PyObject_GetAttrString(PyList_GET_ITEM(stack, i), "header");
                PyObject *match = header ? PyObject_CallMethod(pattern, "match", "O", header) : NULL;
                Py_XDECREF(header);
                if (!match) { Py_DECREF(pattern); goto failed; }
                int matches = PyObject_IsTrue(match);
                Py_DECREF(match);
                if (matches < 0) { Py_DECREF(pattern); goto failed; }
                if (matches) {
                    PyObject *index = PyLong_FromSsize_t(i);
                    int error = !index || PyList_Append(indices, index) < 0;
                    Py_XDECREF(index);
                    if (error) { Py_DECREF(pattern); goto failed; }
                }
            }
            Py_DECREF(pattern);
        }
    } else {
        PyObject *slice = PyObject_GetAttrString(word, "slice_");
        Py_ssize_t start, stop, step, length;
        if (!slice) goto failed;
        int error = PySlice_GetIndicesEx(slice, size, &start, &stop, &step, &length);
        Py_DECREF(slice);
        if (error < 0) goto failed;
        for (Py_ssize_t n = 0, i = start; n < length; ++n, i += step) {
            PyObject *index = PyLong_FromSsize_t(i);
            int failed_index = !index || PyList_Append(indices, index) < 0;
            Py_XDECREF(index);
            if (failed_index) goto failed;
        }
    }
    int inverse = truth_attr(word, "inverse_selection");
    int copy = truth_attr(word, "copy_selected");
    int discard = truth_attr(word, "discard_excluded");
    if (inverse < 0 || copy < 0 || discard < 0) goto failed;
    if (inverse) {
        for (Py_ssize_t n = 0; n < PyList_GET_SIZE(indices); ++n)
            seen[PyLong_AsSsize_t(PyList_GET_ITEM(indices, n))] = 1;
        if (PyList_SetSlice(indices, 0, PyList_GET_SIZE(indices), NULL) < 0) goto failed;
        for (Py_ssize_t i = 0; i < size; ++i) {
            if (!seen[i]) {
                PyObject *index = PyLong_FromSsize_t(i);
                int error = !index || PyList_Append(indices, index) < 0;
                Py_XDECREF(index);
                if (error) goto failed;
            }
        }
        memset(seen, 0, (size_t)size);
    }
    for (Py_ssize_t n = 0; n < PyList_GET_SIZE(indices); ++n) {
        Py_ssize_t i = PyLong_AsSsize_t(PyList_GET_ITEM(indices, n));
        PyObject *column = PyList_GET_ITEM(stack, i);
        if (copy || seen[i]) column = copy_column(builder, column);
        else { Py_INCREF(column); removed[i] = 1; }
        if (!column) goto failed;
        int error = PyList_Append(selected, column);
        Py_DECREF(column);
        if (error < 0) goto failed;
        seen[i] = 1;
    }
    if (discard)
        for (Py_ssize_t i = 0; i < size; ++i)
            if (!seen[i]) {
                PyObject *result = PyObject_CallMethod(PyList_GET_ITEM(stack, i), "drop", NULL);
                if (!result) goto failed;
                Py_DECREF(result);
                removed[i] = 1;
            }
    for (Py_ssize_t i = size; i-- > 0;)
        if (removed[i] && PySequence_DelItem(stack, i) < 0) goto failed;
    Py_DECREF(indices);
    Py_DECREF(filters);
    PyMem_Free(seen);
    PyMem_Free(removed);
    return selected;
failed:
    Py_XDECREF(selected);
    Py_XDECREF(indices);
    Py_XDECREF(filters);
    PyMem_Free(seen);
    PyMem_Free(removed);
    return NULL;
}

static PyObject *quotations(WordBuilder *builder, PyObject *word, int overrides)
{
    if (overrides) {
        PyObject *actual = PyObject_GetAttrString(word, "get_quotations");
        PyObject *expected = binding(builder, "get_quotations");
        if (!actual || !expected) { Py_XDECREF(actual); return NULL; }
        PyObject *implementation = PyMethod_Check(actual)
            ? PyMethod_GET_FUNCTION(actual) : actual;
        if (implementation != expected) {
            PyObject *value = PyObject_CallNoArgs(actual);
            Py_DECREF(actual);
            PyObject *result = value ? PySequence_List(value) : NULL;
            Py_XDECREF(value);
            return result;
        }
        Py_DECREF(actual);
    }
    PyObject *quotes = PyList_New(0);
    PyObject *current = PyObject_GetAttrString(word, "prev");
    PyObject *quotation = binding(builder, "Quotation");
    Py_ssize_t needed = integer_attr(word, "num_quotations");
    if (!quotes || !current || !quotation || PyErr_Occurred()) goto failed;
    while (needed != 0 && current != Py_None) {
        int is_quote = PyObject_IsInstance(current, quotation);
        if (is_quote < 0) goto failed;
        if (!is_quote) break;
        PyObject *quoted = PyObject_GetAttrString(current, "quoted");
        if (!quoted) goto failed;
        if (quoted != Py_None && PyList_Append(quotes, quoted) < 0) {
            Py_DECREF(quoted);
            goto failed;
        }
        Py_DECREF(quoted);
        if (needed > 0) --needed;
        PyObject *previous = PyObject_GetAttrString(current, "prev");
        if (!previous) goto failed;
        Py_SETREF(current, previous);
    }
    Py_DECREF(current);
    if (needed > 0) {
        PyErr_SetString(PyExc_AssertionError, "Missing quotation for combinator");
        Py_DECREF(quotes);
        return NULL;
    }
    return quotes;
failed:
    Py_XDECREF(quotes);
    Py_XDECREF(current);
    return NULL;
}

static int schedule_default_expression(WordBuilder *builder, PyObject *expression, PyObject *stack)
{
    PyObject *first = head(expression);
    if (!first) return -1;
    int result = push_action(builder, 1, first, stack);
    Py_DECREF(first);
    return result;
}

static int schedule_expression(WordBuilder *builder, PyObject *expression, PyObject *stack)
{
    PyObject *actual = PyObject_GetAttrString(expression, "build_stack");
    PyObject *expected = binding(builder, "word_build_stack");
    if (!actual || !expected) { Py_XDECREF(actual); return -1; }
    PyObject *implementation = PyMethod_Check(actual)
        ? PyMethod_GET_FUNCTION(actual) : actual;
    int custom = implementation != expected;
    Py_DECREF(actual);
    return custom ? push_action(builder, 3, expression, stack)
        : schedule_default_expression(builder, expression, stack);
}

static int schedule_combinator(WordBuilder *builder, const char *kind,
                                PyObject *word, PyObject *stack)
{
    if (!strcmp(kind, "repeat")) {
        Py_ssize_t times = integer_attr(word, "times");
        if (PyErr_Occurred()) return -1;
        if (times <= 0) return 0;
        PyObject *actual = PyObject_GetAttrString(word, "get_quotations");
        PyObject *expected = binding(builder, "get_quotations");
        if (!actual || !expected) { Py_XDECREF(actual); return -1; }
        PyObject *implementation = PyMethod_Check(actual)
            ? PyMethod_GET_FUNCTION(actual) : actual;
        int custom = implementation != expected;
        Py_DECREF(actual);
        if (custom) {
            for (Py_ssize_t i = 0; i < times; ++i)
                if (push_action(builder, 2, word, stack) < 0) return -1;
            return 0;
        }
    }
    int conditional = !strcmp(kind, "call") || !strcmp(kind, "ifexists")
        || !strcmp(kind, "ifexistselse") || !strcmp(kind, "ifheaders")
        || !strcmp(kind, "ifheaderselse");
    PyObject *quotes = conditional ? NULL : quotations(builder, word, 1);
    if (!conditional && !quotes) return -1;
    Py_ssize_t n = PyList_GET_SIZE(stack), count = quotes ? PyList_GET_SIZE(quotes) : 0;
    int result = -1;
    if (conditional) {
        Py_ssize_t chosen = 0;
        int apply = 1;
        if (!strcmp(kind, "ifexists") || !strcmp(kind, "ifexistselse")) {
            Py_ssize_t required = integer_attr(word, "count");
            if (PyErr_Occurred()) goto done;
            apply = n >= required;
        } else if (!strcmp(kind, "ifheaders") || !strcmp(kind, "ifheaderselse")) {
            PyObject *headers = PyList_New(n);
            PyObject *predicate = PyObject_GetAttrString(word, "predicate");
            if (!headers || !predicate) {
                Py_XDECREF(headers); Py_XDECREF(predicate); goto done;
            }
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject *header = PyObject_GetAttrString(PyList_GET_ITEM(stack, i), "header");
                if (!header) { Py_DECREF(headers); Py_DECREF(predicate); goto done; }
                PyList_SET_ITEM(headers, i, header);
            }
            PyObject *answer = PyObject_CallOneArg(predicate, headers);
            Py_DECREF(headers); Py_DECREF(predicate);
            if (!answer) goto done;
            apply = PyObject_IsTrue(answer);
            Py_DECREF(answer);
            if (apply < 0) goto done;
        }
        if (!apply && (!strcmp(kind, "ifexistselse") || !strcmp(kind, "ifheaderselse"))) {
            chosen = 1; apply = 1;
        }
        if (apply) {
            quotes = quotations(builder, word, 1);
            if (!quotes) goto done;
            count = PyList_GET_SIZE(quotes);
            if (chosen >= count) {
                PyErr_SetString(PyExc_AssertionError, "Missing quotation for combinator");
                goto done;
            }
            result = schedule_expression(builder, PyList_GET_ITEM(quotes, chosen), stack);
        } else result = 0;
    } else if (!strcmp(kind, "repeat")) {
        Py_ssize_t times = integer_attr(word, "times");
        if (PyErr_Occurred()) goto done;
        if (!count) { PyErr_SetString(PyExc_AssertionError, "Missing quotation"); goto done; }
        result = 0;
        for (Py_ssize_t i = 0; i < times && result == 0; ++i)
            result = schedule_expression(builder, PyList_GET_ITEM(quotes, 0), stack);
    } else if (!strcmp(kind, "map")) {
        Py_ssize_t every = integer_attr(word, "every");
        if (PyErr_Occurred()) goto done;
        if (every <= 0 || n % every) {
            PyErr_Format(PyExc_AssertionError,
                         "Stack length %zd not evenly divisible by every %zd", n, every);
            goto done;
        }
        if (!count) { PyErr_SetString(PyExc_AssertionError, "Missing quotation"); goto done; }
        PyObject *original = PyList_GetSlice(stack, 0, n);
        if (!original || PyList_SetSlice(stack, 0, n, NULL) < 0) {
            Py_XDECREF(original); goto done;
        }
        result = 0;
        for (Py_ssize_t i = n; i > 0 && result == 0; i -= every) {
            PyObject *group = PyList_GetSlice(original, i - every, i);
            if (!group) { result = -1; break; }
            result = push_action(builder, 0, group, stack);
            if (!result) result = schedule_expression(builder, PyList_GET_ITEM(quotes, 0), group);
            Py_DECREF(group);
        }
        Py_DECREF(original);
    } else if (!strcmp(kind, "cleave")) {
        PyObject *original = PyList_GetSlice(stack, 0, n);
        if (!original || PyList_SetSlice(stack, 0, n, NULL) < 0) {
            Py_XDECREF(original); goto done;
        }
        result = 0;
        for (Py_ssize_t i = 0; i < count && result == 0; ++i) {
            PyObject *group = PyList_New(n);
            if (!group) { result = -1; break; }
            for (Py_ssize_t j = 0; j < n; ++j) {
                PyObject *column = copy_column(builder, PyList_GET_ITEM(original, j));
                if (!column) { result = -1; break; }
                PyList_SET_ITEM(group, j, column);
            }
            if (!result) result = push_action(builder, 0, group, stack);
            if (!result) result = schedule_expression(builder, PyList_GET_ITEM(quotes, i), group);
            Py_DECREF(group);
        }
        Py_DECREF(original);
    } else if (!strcmp(kind, "hmap")) {
        PyObject *headers = PyList_New(n), *groups = PyDict_New();
        if (!headers || !groups) { Py_XDECREF(headers); Py_XDECREF(groups); goto done; }
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *column = PyList_GET_ITEM(stack, i);
            PyObject *header = PyObject_GetAttrString(column, "header");
            if (!header) { Py_DECREF(headers); Py_DECREF(groups); goto done; }
            PyList_SET_ITEM(headers, i, header);
            PyObject *group = PyDict_GetItemWithError(groups, header);
            if (!group && !PyErr_Occurred()) {
                group = PyList_New(0);
                if (!group || PyDict_SetItem(groups, header, group) < 0) {
                    Py_XDECREF(group); Py_DECREF(headers); Py_DECREF(groups); goto done;
                }
                Py_DECREF(group);
                group = PyDict_GetItemWithError(groups, header);
            }
            if (!group || PyList_Append(group, column) < 0) {
                Py_DECREF(headers); Py_DECREF(groups); goto done;
            }
        }
        PyObject *unique = PySet_New(headers);
        Py_DECREF(headers);
        PyObject *order = unique ? PySequence_List(unique) : NULL;
        Py_XDECREF(unique);
        if (!order || !count || PyList_SetSlice(stack, 0, n, NULL) < 0) {
            if (!count && !PyErr_Occurred())
                PyErr_SetString(PyExc_AssertionError, "Missing quotation");
            Py_XDECREF(order); Py_DECREF(groups); goto done;
        }
        result = 0;
        for (Py_ssize_t i = PyList_GET_SIZE(order); i-- > 0 && result == 0;) {
            PyObject *group = PyDict_GetItemWithError(groups, PyList_GET_ITEM(order, i));
            if (!group) { result = -1; break; }
            result = push_action(builder, 0, group, stack);
            if (!result) result = schedule_expression(builder, PyList_GET_ITEM(quotes, 0), group);
        }
        Py_DECREF(order); Py_DECREF(groups);
    }
done:
    Py_XDECREF(quotes);
    return result;
}

static PyObject *new_group(WordBuilder *builder, int allow_drops)
{
    PyObject *class_ = binding(builder, "GroupShared");
    PyObject *group = class_ ? PyObject_CallNoArgs(class_) : NULL;
    if (group && PyObject_SetAttrString(group, "allow_drops",
                                       allow_drops ? Py_True : Py_False) < 0)
        Py_CLEAR(group);
    return group;
}

static PyObject *new_column(WordBuilder *builder, const char *name, PyObject *header,
                             PyObject *group, PyObject *kwargs)
{
    PyObject *classes = binding(builder, "classes");
    PyObject *class_ = classes ? PyDict_GetItemString(classes, name) : NULL;
    if (!class_) {
        if (!PyErr_Occurred()) PyErr_Format(PyExc_RuntimeError, "Missing column class %s", name);
        return NULL;
    }
    PyObject *arguments = kwargs ? PyDict_Copy(kwargs) : PyDict_New();
    PyObject *args = PyTuple_New(0);
    if (!arguments || !args) { Py_XDECREF(arguments); Py_XDECREF(args); return NULL; }
    if ((header && PyDict_SetItemString(arguments, "header", header) < 0)
        || (group && PyDict_SetItemString(arguments, "group", group) < 0)) {
        Py_DECREF(arguments); Py_DECREF(args); return NULL;
    }
    PyObject *column = PyObject_Call(class_, args, arguments);
    Py_DECREF(arguments); Py_DECREF(args);
    return column;
}

static int input_append(PyObject *column, PyObject *inputs)
{
    PyObject *shared = PyObject_GetAttrString(column, "shared");
    PyObject *open = shared ? PyObject_GetAttrString(shared, "open_inputs") : NULL;
    Py_XDECREF(shared);
    if (!open) return -1;
    int result = list_extend(open, inputs);
    Py_DECREF(open);
    return result;
}

static int kwargs_attr(PyObject *kwargs, PyObject *word, const char *name)
{
    PyObject *value = PyObject_GetAttrString(word, name);
    if (!value) return -1;
    int result = PyDict_SetItemString(kwargs, name, value);
    Py_DECREF(value);
    return result;
}

static int numeric_word(WordBuilder *builder, const char *kind,
                         PyObject *word, PyObject *stack)
{
    Py_ssize_t n = PyList_GET_SIZE(stack);
    int reduction = !strcmp(kind, "reduction") || !strcmp(kind, "coalesce")
        || !strcmp(kind, "join") || !strcmp(kind, "rolling_reduction");
    int last = !strcmp(kind, "divlast") || !strcmp(kind, "sublast");
    if (last && n < 2) {
        PyErr_Format(PyExc_ValueError, "%s requires at least one column and a %s",
                     !strcmp(kind, "divlast") ? "div_last" : "sub_last",
                     !strcmp(kind, "divlast") ? "denominator" : "subtrahend");
        return -1;
    }
    if (!strcmp(kind, "join") && n < 2) {
        PyErr_SetString(PyExc_IndexError, "join requires two columns");
        return -1;
    }
    if (!n) {
        if (!strcmp(kind, "rolling_reduction")) {
            PyErr_SetString(PyExc_IndexError, "Empty rolling reduction");
            return -1;
        }
        return 0;
    }
    Py_ssize_t start = !strcmp(kind, "join") ? n - 2 : 0;
    if (!strcmp(kind, "join")) n = 2;
    const char *class_ = !strcmp(kind, "reduction") ? "ReductionColumn"
        : !strcmp(kind, "coalesce") ? "CoalesceColumn"
        : !strcmp(kind, "divlast") ? "DivideByLastColumn"
        : !strcmp(kind, "sublast") ? "SubtractLastColumn"
        : !strcmp(kind, "rolling") || !strcmp(kind, "rolling_reduction") ? "RollingColumn"
        : !strcmp(kind, "period") ? "PeriodicityColumn"
        : !strcmp(kind, "start") ? "StartColumn"
        : !strcmp(kind, "fillfirst") ? "FillFirstColumn"
        : !strcmp(kind, "fill") ? "FillColumn"
        : !strcmp(kind, "ffill") ? "FFillColumn"
        : !strcmp(kind, "join") ? "JoinColumn" : "GroupOperatorColumn";
    PyObject *kwargs = PyDict_New(), *group = NULL;
    PyObject *inputs = PyList_GetSlice(stack, start, start + n);
    if (!kwargs || !inputs) goto failed;
    if (!strcmp(kind, "group") || !strcmp(kind, "reduction")
        || !strcmp(kind, "rolling") || !strcmp(kind, "rolling_reduction"))
        if (kwargs_attr(kwargs, word, "operation") < 0) goto failed;
    if (!strcmp(kind, "group") && kwargs_attr(kwargs, word, "ascending") < 0) goto failed;
    if (!strcmp(kind, "reduction") && kwargs_attr(kwargs, word, "ignore_nans") < 0) goto failed;
    if ((!strcmp(kind, "rolling") || !strcmp(kind, "rolling_reduction"))
        && kwargs_attr(kwargs, word, "window") < 0) goto failed;
    if (!strcmp(kind, "rolling_reduction")
        && PyDict_SetItemString(kwargs, "reduction", Py_True) < 0) goto failed;
    const char *parameter = !strcmp(kind, "period") ? "periodicity"
        : !strcmp(kind, "start") ? "start"
        : !strcmp(kind, "fillfirst") || !strcmp(kind, "ffill") ? "lookback"
        : !strcmp(kind, "fill") ? "value" : !strcmp(kind, "join") ? "date" : NULL;
    if (parameter && kwargs_attr(kwargs, word, parameter) < 0) goto failed;
    if (!strcmp(kind, "ffill") && kwargs_attr(kwargs, word, "leave_end") < 0) goto failed;
    if (!strcmp(kind, "group") || !strcmp(kind, "reduction")
        || !strcmp(kind, "coalesce") || last)
        if (kwargs_attr(kwargs, word, "name") < 0) goto failed;
    int grouped = !strcmp(kind, "group") || !strcmp(kind, "rolling")
        || !strcmp(kind, "start") || !strcmp(kind, "fillfirst") || last;
    if (grouped) {
        int allow = !strcmp(kind, "group") ? truth_attr(word, "allow_group_drops") : 1;
        if (allow < 0 || !(group = new_group(builder, allow))) goto failed;
    }
    if (PyList_SetSlice(stack, start, start + n, NULL) < 0) goto failed;
    Py_ssize_t count = reduction ? 1 : last ? n - 1 : n;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *header = PyObject_GetAttrString(PyList_GET_ITEM(inputs, i), "header");
        PyObject *column = header ? new_column(builder, class_, header, group, kwargs) : NULL;
        Py_XDECREF(header);
        if (!column) goto failed;
        PyObject *chosen = reduction || (last && i == 0) ? Py_NewRef(inputs)
            : last ? PyList_New(0) : PyList_GetSlice(inputs, i, i + 1);
        if (!chosen || input_append(column, chosen) < 0 || PyList_Append(stack, column) < 0) {
            Py_XDECREF(chosen); Py_DECREF(column); goto failed;
        }
        Py_DECREF(chosen); Py_DECREF(column);
    }
    Py_DECREF(kwargs); Py_DECREF(inputs); Py_XDECREF(group);
    return 0;
failed:
    Py_XDECREF(kwargs); Py_XDECREF(inputs); Py_XDECREF(group);
    return -1;
}

static int generator_word(WordBuilder *builder, const char *kind,
                           PyObject *word, PyObject *stack)
{
    if (!strcmp(kind, "constant")) {
        PyObject *constants = PyObject_GetAttrString(word, "constants");
        if (!constants) return -1;
        Py_ssize_t count = PySequence_Size(constants);
        for (Py_ssize_t i = 0; i < count; ++i) {
            PyObject *value = PySequence_GetItem(constants, i);
            PyObject *repr = value ? PyObject_Str(value) : NULL;
            PyObject *safe = repr ? PyObject_CallMethod(repr, "replace", "ss", "-", "_") : NULL;
            Py_XDECREF(repr);
            PyObject *suffix = safe ? PyObject_CallMethod(safe, "replace", "ss", ".", "_") : NULL;
            Py_XDECREF(safe);
            PyObject *header = suffix ? PyUnicode_FromFormat("c%U", suffix) : NULL;
            Py_XDECREF(suffix);
            PyObject *kwargs = PyDict_New();
            PyObject *generate = PyObject_GetAttrString(word, "generate");
            PyObject *generators = binding(builder, "generators");
            int native_generator = generate && generators
                && generate == PyDict_GetItemString(generators, "constant");
            PyObject *partial = binding(builder, "partial");
            PyObject *generator = generate && partial && value
                ? PyObject_CallFunctionObjArgs(partial, generate, value, NULL) : NULL;
            Py_XDECREF(generate);
            PyObject *column = NULL;
            if (header && kwargs && generator
                && PyDict_SetItemString(kwargs, "generator", generator) == 0
                && kwargs_attr(kwargs, word, "name") == 0)
                column = new_column(builder, "GeneratorColumn", header, NULL, kwargs);
            if (column && native_generator
                && PyObject_SetAttrString(column, "_native_generator", generator) < 0)
                Py_CLEAR(column);
            Py_XDECREF(kwargs); Py_XDECREF(generator); Py_XDECREF(header);
            if (!column || !value
                || PyObject_SetAttrString(column, "_native_value", value) < 0
                || (native_generator && PyObject_SetAttrString(column, "_native_kind",
                                          PyDict_GetItemString(builder->bindings, "constant_tag")) < 0)
                || PyList_Append(stack, column) < 0) {
                Py_XDECREF(column); Py_XDECREF(value); Py_DECREF(constants); return -1;
            }
            Py_DECREF(column); Py_DECREF(value);
        }
        Py_DECREF(constants);
        return count < 0 ? -1 : 0;
    }
    PyObject *kwargs = PyDict_New();
    PyObject *name = PyObject_GetAttrString(word, "name");
    PyObject *column = NULL;
    if (kwargs && name && kwargs_attr(kwargs, word, "generator") == 0
        && PyDict_SetItemString(kwargs, "name", name) == 0)
        column = new_column(builder, "GeneratorColumn", name, NULL, kwargs);
    Py_XDECREF(kwargs); Py_XDECREF(name);
    if (!column) return -1;
    PyObject *generator = PyObject_GetAttrString(word, "generator");
    PyObject *generators = binding(builder, "generators");
    if (!generator || !generators) {
        Py_XDECREF(generator); Py_DECREF(column); return -1;
    }
    int native_generator = generator && generators
        && generator == PyDict_GetItemString(generators, kind);
    PyObject *tag = PyUnicode_FromString(native_generator ? kind : "generator");
    int result = !tag || PyObject_SetAttrString(column, "_native_kind", tag) < 0
        || (native_generator && PyObject_SetAttrString(column, "_native_generator", generator) < 0)
        || PyList_Append(stack, column) < 0 ? -1 : 0;
    Py_DECREF(generator); Py_XDECREF(tag); Py_DECREF(column);
    return result;
}

static int saved_word(WordBuilder *builder, PyObject *word, PyObject *stack)
{
    PyObject *predicate = binding(builder, "plain_saved");
    PyObject *plain = predicate ? PyObject_CallOneArg(predicate, word) : NULL;
    if (!plain) return -1;
    int trusted = PyObject_IsTrue(plain);
    Py_DECREF(plain);
    if (trusted < 0) return -1;
    if (!trusted) PyDict_Clear(builder->metadata);
    PyObject *key = PyObject_GetAttrString(word, "key");
    if (!key) return -1;
    PyObject *metadata = PyDict_GetItemWithError(builder->metadata, key);
    if (metadata) Py_INCREF(metadata);
    else if (!PyErr_Occurred()) {
        PyObject *getter = binding(builder, "get_client");
        PyObject *client = getter ? PyObject_CallNoArgs(getter) : NULL;
        if (client && trusted) {
            PyObject *prefetch = binding(builder, "prefetch_saved");
            PyObject *cache = prefetch ? PyObject_CallFunctionObjArgs(prefetch, client, word, NULL) : NULL;
            if (cache && cache != Py_None && PyDict_Update(builder->metadata, cache) < 0)
                Py_CLEAR(cache);
            if (cache) metadata = Py_XNewRef(PyDict_GetItemWithError(builder->metadata, key));
            Py_XDECREF(cache);
        }
        if (client && !metadata && !PyErr_Occurred())
            metadata = PyObject_CallMethod(client, "get_metadata", "O", key);
        Py_XDECREF(client);
        if (metadata && PyDict_SetItem(builder->metadata, key, metadata) < 0) Py_CLEAR(metadata);
    }
    if (metadata && PySequence_Size(metadata) == 0) {
        PyErr_Format(PyExc_KeyError, "Db key '%U' not found", key);
        Py_CLEAR(metadata);
    }
    Py_DECREF(key);
    if (!metadata || PyErr_Occurred()) { Py_XDECREF(metadata); return -1; }
    PyObject *kwargs = PyDict_New();
    if (!kwargs) { Py_DECREF(metadata); return -1; }
    Py_ssize_t count = PySequence_Size(metadata);
    int result = count < 0 ? -1 : 0;
    for (Py_ssize_t i = 0; i < count && !result; ++i) {
        PyObject *md = PySequence_GetItem(metadata, i);
        PyObject *header = md ? PyObject_GetAttrString(md, "col_header") : NULL;
        PyObject *row = md ? PyObject_GetAttrString(md, "row_header") : NULL;
        if (header && row && PyObject_IsTrue(row) > 0) {
            PyObject *combined = PyUnicode_FromFormat("%U$%U", header, row);
            Py_SETREF(header, combined);
        }
        PyObject *column = NULL;
        if (md && header && row && PyDict_SetItemString(kwargs, "md", md) == 0)
            column = new_column(builder, "SavedColumn", header, NULL, kwargs);
        if (!column || PyList_Append(stack, column) < 0) result = -1;
        Py_XDECREF(column); Py_XDECREF(md); Py_XDECREF(header); Py_XDECREF(row);
    }
    Py_DECREF(kwargs); Py_DECREF(metadata);
    return result;
}

static PyObject *alphabet_label(Py_ssize_t number)
{
    char buffer[32];
    int position = 31;
    buffer[position] = '\0';
    do {
        buffer[--position] = (char)('a' + number % 26);
        number = number / 26 - 1;
    } while (number >= 0);
    return PyUnicode_FromString(buffer + position);
}

static int header_word(WordBuilder *builder, const char *kind,
                        PyObject *word, PyObject *stack)
{
    Py_ssize_t n = PyList_GET_SIZE(stack);
    PyObject *headers = NULL, *parameter = NULL, *replacement = NULL, *alphabet = NULL;
    if (!strcmp(kind, "hset") || !strcmp(kind, "hsetall")) {
        headers = PyObject_GetAttrString(word, "headers");
        if (!headers) goto failed;
        Py_ssize_t count = PySequence_Size(headers);
        if (count < 0) goto failed;
        if ((!strcmp(kind, "hset") && count > n) || (!count && n)) {
            PyErr_SetString(PyExc_AssertionError, "Insufficient headers or columns");
            goto failed;
        }
        for (Py_ssize_t i = !strcmp(kind, "hset") ? n - count : 0; i < n; ++i) {
            Py_ssize_t index = !strcmp(kind, "hset") ? i - n + count : (i - n) % count;
            if (index < 0) index += count;
            PyObject *header = PySequence_GetItem(headers, index);
            int error = !header || PyObject_SetAttrString(PyList_GET_ITEM(stack, i), "header", header) < 0;
            Py_XDECREF(header);
            if (error) goto failed;
        }
    } else if (!strcmp(kind, "hsort")) {
        PyObject *items = PyList_New(n);
        if (!items) goto failed;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *header = PyObject_GetAttrString(PyList_GET_ITEM(stack, i), "header");
            PyObject *index = PyLong_FromSsize_t(i);
            PyObject *pair = header && index ? PyTuple_Pack(2, header, index) : NULL;
            Py_XDECREF(header); Py_XDECREF(index);
            if (!pair) { Py_DECREF(items); goto failed; }
            PyList_SET_ITEM(items, i, pair);
        }
        if (PyList_Sort(items) < 0) { Py_DECREF(items); goto failed; }
        PyObject *ordered = PyList_New(n);
        if (!ordered) { Py_DECREF(items); goto failed; }
        for (Py_ssize_t i = 0; i < n; ++i) {
            Py_ssize_t index = PyLong_AsSsize_t(PyTuple_GET_ITEM(PyList_GET_ITEM(items, i), 1));
            PyList_SET_ITEM(ordered, i, Py_NewRef(PyList_GET_ITEM(stack, index)));
        }
        int result = PyList_SetSlice(stack, 0, n, ordered);
        Py_DECREF(items); Py_DECREF(ordered);
        if (result < 0) goto failed;
    } else {
        int regex = 0;
        if (!strcmp(kind, "happly")) parameter = PyObject_GetAttrString(word, "header_func");
        else if (!strcmp(kind, "hformat")) parameter = PyObject_GetAttrString(word, "format_spec");
        else if (!strcmp(kind, "hreplace")) {
            parameter = PyObject_GetAttrString(word, "old");
            replacement = PyObject_GetAttrString(word, "new");
            regex = truth_attr(word, "regex");
            if (regex < 0 || !parameter || !replacement) goto failed;
            if (regex || !PyUnicode_Check(parameter)) {
                PyObject *flags = PyObject_GetAttrString(word, "flags");
                PyObject *compile = binding(builder, "compile");
                PyObject *pattern = flags && compile
                    ? PyObject_CallFunctionObjArgs(compile, parameter, flags, NULL) : NULL;
                Py_XDECREF(flags);
                if (!pattern) goto failed;
                Py_SETREF(parameter, pattern);
                regex = 1;
            }
        } else if (!strcmp(kind, "hindex")) {
            PyObject *start = PyObject_GetAttrString(word, "start");
            PyObject *stop = PyObject_GetAttrString(word, "stop");
            parameter = start && stop ? PySlice_New(start, stop, Py_None) : NULL;
            Py_XDECREF(start); Py_XDECREF(stop);
        }
        if (!strcmp(kind, "halpha")) {
            PyObject *actual = PyObject_GetAttrString(word, "alphabet_generator");
            PyObject *expected = binding(builder, "alphabet_generator");
            if (!actual || !expected) { Py_XDECREF(actual); goto failed; }
            if (actual != expected) {
                PyObject *value = PyObject_CallNoArgs(actual);
                alphabet = value ? PyObject_GetIter(value) : NULL;
                Py_XDECREF(value);
                if (!alphabet) { Py_DECREF(actual); goto failed; }
            }
            Py_DECREF(actual);
        }
        if (!parameter && strcmp(kind, "halpha")) goto failed;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *column = PyList_GET_ITEM(stack, i);
            PyObject *old = PyObject_GetAttrString(column, "header"), *new_ = NULL;
            if (!old) goto failed;
            if (!strcmp(kind, "happly")) new_ = PyObject_CallOneArg(parameter, old);
            else if (!strcmp(kind, "hformat")) new_ = PyObject_CallMethod(parameter, "format", "O", old);
            else if (!strcmp(kind, "hreplace")) new_ = regex
                ? PyObject_CallMethod(parameter, "sub", "OO", replacement, old)
                : PyObject_CallMethod(old, "replace", "OO", parameter, replacement);
            else if (!strcmp(kind, "hindex")) new_ = PyObject_GetItem(old, parameter);
            else new_ = alphabet ? PyIter_Next(alphabet) : alphabet_label(i);
            if (!new_ && alphabet && !PyErr_Occurred())
                PyErr_SetNone(PyExc_StopIteration);
            Py_DECREF(old);
            int error = !new_ || PyObject_SetAttrString(column, "header", new_) < 0;
            Py_XDECREF(new_);
            if (error) goto failed;
        }
    }
    Py_XDECREF(headers); Py_XDECREF(parameter); Py_XDECREF(replacement); Py_XDECREF(alphabet);
    return 0;
failed:
    Py_XDECREF(headers); Py_XDECREF(parameter); Py_XDECREF(replacement); Py_XDECREF(alphabet);
    return -1;
}

static int operate_word(WordBuilder *builder, const char *kind, PyObject *word, PyObject *stack)
{
    Py_ssize_t n = PyList_GET_SIZE(stack);
    if (!kind) {
        PyObject *result = PyObject_CallMethod(word, "operate", "O", stack);
        if (!result) return -1;
        Py_DECREF(result);
        return 0;
    }
    if (!strcmp(kind, "noop") || !strcmp(kind, "quote")) {
        int required = truth_attr(word, "raise_on_empty");
        if (required < 0) return -1;
        if (required && !n) {
            PyObject *name = PyObject_GetAttrString(word, "name");
            if (name) PyErr_Format(PyExc_IndexError, "Empty stack for %U", name);
            Py_XDECREF(name);
            return -1;
        }
        return 0;
    }
    if (!strcmp(kind, "constant") || !strcmp(kind, "generator")
        || !strcmp(kind, "random") || !strcmp(kind, "timestamp")
        || !strcmp(kind, "ordinal") || !strcmp(kind, "daycount") || !strcmp(kind, "yearfrac"))
        return generator_word(builder, kind, word, stack);
    if (!strcmp(kind, "saved")) return saved_word(builder, word, stack);
    if (!strcmp(kind, "pandas")) {
        PyObject *pandas = PyObject_GetAttrString(word, "pandas");
        PyObject *prepare = binding(builder, "prepare_pandas");
        PyObject *prepared = pandas && prepare ? PyObject_CallOneArg(prepare, pandas) : NULL;
        PyObject *headers = prepared ? PyObject_GetAttrString(pandas, "columns") : NULL;
        Py_XDECREF(prepared);
        PyObject *group = new_group(builder, 0), *kwargs = PyDict_New();
        if (!pandas || !headers || !group || !kwargs
            || PyDict_SetItemString(kwargs, "pandas", pandas) < 0
            || kwargs_attr(kwargs, word, "round_") < 0) {
            Py_XDECREF(pandas); Py_XDECREF(headers); Py_XDECREF(group); Py_XDECREF(kwargs);
            return -1;
        }
        Py_ssize_t count = PySequence_Size(headers);
        int result = count < 0 ? -1 : 0;
        for (Py_ssize_t i = 0; i < count && !result; ++i) {
            PyObject *header = PySequence_GetItem(headers, i);
            PyObject *column = header ? new_column(builder, "PandasColumn", header, group, kwargs) : NULL;
            Py_XDECREF(header);
            if (!column || PyList_Append(stack, column) < 0) result = -1;
            Py_XDECREF(column);
        }
        Py_DECREF(pandas); Py_DECREF(headers); Py_DECREF(group); Py_DECREF(kwargs);
        return result;
    }
    if (!strncmp(kind, "h", 1)) return header_word(builder, kind, word, stack);
    if (!strcmp(kind, "drop")) return PyList_SetSlice(stack, 0, n, NULL);
    if (!strcmp(kind, "reverse")) return PyList_Reverse(stack);
    if (!strcmp(kind, "roll")) {
        if (!n) { PyErr_SetString(PyExc_IndexError, "pop from empty list"); return -1; }
        PyObject *column = Py_NewRef(PyList_GET_ITEM(stack, n - 1));
        int result = PySequence_DelItem(stack, n - 1);
        if (!result) result = PyList_Insert(stack, 0, column);
        Py_DECREF(column);
        return result;
    }
    if (!strcmp(kind, "interleave")) {
        if (!n) return 0;
        Py_ssize_t parts = integer_attr(word, "parts");
        if (PyErr_Occurred()) return -1;
        if (parts <= 0 || n % parts) {
            PyErr_Format(PyExc_AssertionError, "Stack not divisible by %zd", parts);
            return -1;
        }
        PyObject *ordered = PyList_New(n);
        if (!ordered) return -1;
        Py_ssize_t count = n / parts;
        for (Py_ssize_t i = 0; i < n; ++i) {
            Py_ssize_t index = (i % parts) * count + i / parts;
            PyList_SET_ITEM(ordered, i, Py_NewRef(PyList_GET_ITEM(stack, index)));
        }
        int result = PyList_SetSlice(stack, 0, n, ordered);
        Py_DECREF(ordered);
        return result;
    }
    if (!strcmp(kind, "resample")) {
        for (Py_ssize_t i = 0; i < n; ++i)
            if (set_attr_from(PyList_GET_ITEM(stack, i), "resampler", word, "method") < 0)
                return -1;
        return 0;
    }
    if (!strcmp(kind, "bound")) {
        PyObject *bound = PyObject_GetAttrString(word, "bound");
        Py_ssize_t count = integer_attr(word, "operate_count");
        if (!bound || PyErr_Occurred()) { Py_XDECREF(bound); return -1; }
        PyObject *values = PySequence_List(bound);
        Py_DECREF(bound);
        if (!values) return -1;
        int result = 0;
        if (count)
            for (Py_ssize_t i = 0; i < PyList_GET_SIZE(values); ++i) {
                PyObject *column = copy_column(builder, PyList_GET_ITEM(values, i));
                if (!column) { result = -1; break; }
                PyList_SetItem(values, i, column);
            }
        if (!result) result = list_extend(stack, values);
        Py_DECREF(values);
        PyObject *next = PyLong_FromSsize_t(count + 1);
        if (!next || PyObject_SetAttrString(word, "operate_count", next) < 0) result = -1;
        Py_XDECREF(next);
        return result;
    }
    if (!strcmp(kind, "compose") || !strcmp(kind, "partial")) {
        PyObject *quotes = quotations(builder, word, 1), *expression = NULL;
        if (!quotes) return -1;
        if (!strcmp(kind, "partial")) {
            PyObject *classes = binding(builder, "classes");
            PyObject *class_ = classes ? PyDict_GetItemString(classes, "BoundWord") : NULL;
            PyObject *vocab = PyObject_GetAttrString(word, "vocab");
            PyObject *bound = PyList_GetSlice(stack, 0, n);
            PyObject *bound_word = class_ && vocab && bound
                ? PyObject_CallFunctionObjArgs(class_, vocab, bound, NULL) : NULL;
            Py_XDECREF(vocab); Py_XDECREF(bound);
            if (bound_word && PyList_GET_SIZE(quotes))
                expression = PyNumber_Add(bound_word, PyList_GET_ITEM(quotes, 0));
            Py_XDECREF(bound_word);
            if (expression && PyList_SetSlice(stack, 0, n, NULL) < 0) Py_CLEAR(expression);
        } else {
            for (Py_ssize_t i = PyList_GET_SIZE(quotes); i-- > 0;) {
                if (!expression) expression = Py_NewRef(PyList_GET_ITEM(quotes, i));
                else {
                    PyObject *combined = PyNumber_Add(expression, PyList_GET_ITEM(quotes, i));
                    Py_SETREF(expression, combined);
                    if (!expression) break;
                }
            }
        }
        Py_DECREF(quotes);
        if (!expression) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_AssertionError, "Missing quotation");
            return -1;
        }
        int result = PyObject_SetAttrString(word, "quoted", expression);
        Py_DECREF(expression);
        return result;
    }
    return numeric_word(builder, kind, word, stack);
}

static int run_actions(WordBuilder *builder)
{
    while (builder->size) {
        WordAction action = builder->items[--builder->size];
        if (!action.run) {
            int result = list_extend(action.stack, action.value);
            Py_DECREF(action.value); Py_DECREF(action.stack);
            if (result < 0) return -1;
            continue;
        }
        if (action.run == 2 || action.run == 3) {
            PyDict_Clear(builder->metadata);
            int result = -1;
            if (action.run == 3) {
                PyObject *value = PyObject_CallMethod(action.value, "build_stack", "O", action.stack);
                result = value ? 0 : -1;
                Py_XDECREF(value);
            } else {
                PyObject *quotes = quotations(builder, action.value, 1);
                if (quotes) {
                    if (PyList_GET_SIZE(quotes))
                        result = schedule_expression(builder, PyList_GET_ITEM(quotes, 0), action.stack);
                    else PyErr_SetString(PyExc_AssertionError, "Missing quotation for combinator");
                }
                Py_XDECREF(quotes);
            }
            PyDict_Clear(builder->metadata);
            Py_DECREF(action.value); Py_DECREF(action.stack);
            if (result < 0) return -1;
            continue;
        }
        PyObject *word = action.value;
        int error = 0;
        while (word != Py_None) {
            int called = truth_attr(word, "called");
            if (called < 0) { error = -1; break; }
            if (!called) {
                PyDict_Clear(builder->metadata);
                PyObject *result = PyObject_CallNoArgs(word);
                if (!result) { error = -1; break; }
                Py_DECREF(result);
            }
            PyObject *selected = select_columns(builder, word, action.stack);
            PyObject *next = PyObject_GetAttrString(word, "next_");
            PyObject *kinds = binding(builder, "word_kinds");
            PyObject *kind_object = kinds
                ? PyDict_GetItemWithError(kinds, (PyObject *)Py_TYPE(word)) : NULL;
            const char *kind = kind_object ? PyUnicode_AsUTF8(kind_object) : NULL;
            if (kind) {
                PyObject *implementations = binding(builder, "word_operate_methods");
                PyObject *expected = implementations
                    ? PyDict_GetItemWithError(implementations, (PyObject *)Py_TYPE(word)) : NULL;
                PyObject *actual = PyObject_GetAttrString(word, "operate");
                if (!actual || !expected) {
                    Py_XDECREF(actual); Py_XDECREF(selected); Py_XDECREF(next);
                    error = -1; break;
                }
                PyObject *implementation = PyMethod_Check(actual) ? PyMethod_GET_FUNCTION(actual) : actual;
                if (implementation != expected) kind = NULL;
                Py_DECREF(actual);
            }
            if (!selected || !next || !kinds || PyErr_Occurred()) {
                Py_XDECREF(selected); Py_XDECREF(next); error = -1; break;
            }
            if (!kind || strcmp(kind, "saved")) PyDict_Clear(builder->metadata);
            int control = kind && (!strcmp(kind, "call") || !strcmp(kind, "map")
                || !strcmp(kind, "repeat") || !strcmp(kind, "cleave")
                || !strcmp(kind, "hmap") || !strncmp(kind, "if", 2));
            if (control) {
                if (push_action(builder, 1, next, action.stack) < 0
                    || push_action(builder, 0, selected, action.stack) < 0
                    || schedule_combinator(builder, kind, word, selected) < 0)
                    error = -1;
                Py_DECREF(next); Py_DECREF(selected);
                break;
            }
            if (operate_word(builder, kind, word, selected) < 0
                || list_extend(action.stack, selected) < 0)
                error = -1;
            Py_DECREF(selected);
            if (error) { Py_DECREF(next); break; }
            Py_SETREF(word, next);
        }
        Py_DECREF(word); Py_DECREF(action.stack);
        if (error) return -1;
    }
    return 0;
}

static void clear_builder(WordBuilder *builder)
{
    for (Py_ssize_t i = 0; i < builder->size; ++i) {
        Py_DECREF(builder->items[i].value); Py_DECREF(builder->items[i].stack);
    }
    PyMem_Free(builder->items);
    Py_XDECREF(builder->metadata);
}

PyObject *pt_build_stack(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *expression, *initial, *bindings;
    if (!PyArg_ParseTuple(args, "OOO:build_stack", &expression, &initial, &bindings))
        return NULL;
    if (!PyDict_Check(bindings) || (initial != Py_None && !PyList_Check(initial))) {
        PyErr_SetString(PyExc_TypeError, "Word stack and bindings must be a list and dict");
        return NULL;
    }
    PyObject *stack = initial == Py_None ? PyList_New(0) : Py_NewRef(initial);
    WordBuilder builder = { .bindings = bindings, .metadata = PyDict_New() };
    if (!stack || !builder.metadata || schedule_default_expression(&builder, expression, stack) < 0
        || run_actions(&builder) < 0) Py_CLEAR(stack);
    clear_builder(&builder);
    return stack;
}

PyObject *pt_operate_word(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *word, *stack, *bindings;
    const char *kind;
    if (!PyArg_ParseTuple(args, "OOsO:operate_word", &word, &stack, &kind, &bindings))
        return NULL;
    if (!PyList_Check(stack) || !PyDict_Check(bindings)) {
        PyErr_SetString(PyExc_TypeError, "Word stack and bindings must be a list and dict");
        return NULL;
    }
    WordBuilder builder = { .bindings = bindings, .metadata = PyDict_New() };
    int result = -1;
    PyObject *kinds = binding(&builder, "word_kinds");
    PyObject *name = PyUnicode_FromString(kind);
    PyObject *values = kinds && PyDict_Check(kinds) ? PyDict_Values(kinds) : NULL;
    if (kinds && !PyDict_Check(kinds))
        PyErr_SetString(PyExc_TypeError, "Word kind bindings must be a dict");
    int valid = values && name ? PySequence_Contains(values, name) : -1;
    Py_XDECREF(values); Py_XDECREF(name);
    if (valid == 0) PyErr_SetString(PyExc_ValueError, "Unknown built-in Word operation");
    if (builder.metadata && valid == 1) {
        int control = !strcmp(kind, "call") || !strcmp(kind, "map")
            || !strcmp(kind, "repeat") || !strcmp(kind, "cleave")
            || !strcmp(kind, "hmap") || !strncmp(kind, "if", 2);
        result = control ? schedule_combinator(&builder, kind, word, stack)
            : operate_word(&builder, kind, word, stack);
        if (!result) result = run_actions(&builder);
    }
    clear_builder(&builder);
    return result < 0 ? NULL : Py_NewRef(Py_None);
}

PyObject *pt_word_quotations(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *word, *bindings;
    if (!PyArg_ParseTuple(args, "OO:word_quotations", &word, &bindings)) return NULL;
    if (!PyDict_Check(bindings)) {
        PyErr_SetString(PyExc_TypeError, "Word bindings must be a dict"); return NULL;
    }
    WordBuilder builder = { .bindings = bindings };
    return quotations(&builder, word, 0);
}

PyObject *pt_alphabet_label(PyObject *module, PyObject *value)
{
    (void)module;
    Py_ssize_t index = PyLong_AsSsize_t(value);
    if (PyErr_Occurred()) return NULL;
    if (index < 0) {
        PyErr_SetString(PyExc_ValueError, "Alphabet index must be nonnegative"); return NULL;
    }
    return alphabet_label(index);
}
