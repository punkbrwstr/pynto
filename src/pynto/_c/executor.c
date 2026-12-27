#include "graph.h"
#include "storage.h"
#include "storage_values.h"
#include <fenv.h>
#include <math.h>

static int stat_integer(PtGraph *graph, const char *name, Py_ssize_t value)
{
    PyObject *number = PyLong_FromSsize_t(value);
    if (!number) return -1;
    int result = PyDict_SetItemString(graph->stats, name, number);
    Py_DECREF(number);
    return result;
}

double pt_graph_clock(PtGraph *graph)
{
    PyObject *clock = pt_graph_binding(graph, "perf_counter");
    PyObject *value = clock ? PyObject_CallNoArgs(clock) : NULL;
    if (!value) return -1;
    double result = PyFloat_AsDouble(value);
    Py_DECREF(value);
    return result;
}

int pt_graph_stat_seconds(PtGraph *graph, const char *name, double value)
{
    PyObject *number = PyFloat_FromDouble(value);
    if (!number) return -1;
    int result = PyDict_SetItemString(graph->stats, name, number);
    Py_DECREF(number);
    return result;
}

PyObject *pt_graph_array(PtGraph *graph, PyObject *owner, PtArray array, Py_ssize_t offset)
{
    PyObject *view = pt_graph_binding(graph, "array_view");
    return view ? PyObject_CallFunction(view, "Onnn", owner,
        (Py_ssize_t)array.rows, (Py_ssize_t)array.columns, offset) : NULL;
}

static PyObject *native_sources(PtGraph *graph, PtStore *store, Py_ssize_t *count)
{
    PtStoredColumn *columns = PyMem_Calloc((size_t)graph->request_count, sizeof(*columns));
    PtStoreRead *reads = PyMem_Calloc((size_t)graph->request_count, sizeof(*reads));
    PyObject *response = NULL;
    if (!columns || !reads) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < graph->request_count; ++i) {
        PtSourceRequest *request = &graph->requests[i];
        if (!request->expected) continue;
        if (pt_stored_column(request->metadata, &columns[i]) < 0) goto done;
        Py_ssize_t offset, expected;
        int active = pt_stored_read(&columns[i], request->range.start,
            request->range.stop, &reads[*count], &offset, &expected);
        if (active < 0) goto done;
        if (offset != request->offset || expected != request->expected
            || columns[i].type != request->type) {
            PyErr_SetString(PyExc_ValueError, "Source metadata changed during request planning");
            goto done;
        }
        *count += active;
    }
    response = pt_store_reads(store, reads, *count);
done:
    if (columns)
        for (Py_ssize_t i = 0; i < graph->request_count; ++i)
            Py_XDECREF(columns[i].key);
    PyMem_Free(columns); PyMem_Free(reads);
    return response;
}

static void storage_error(PtGraph *graph, PyObject *connection)
{
    if (!PyErr_ExceptionMatches(PtStorageError)) return;
    PyObject *error = PyErr_GetRaisedException();
    PyObject *translate = pt_graph_binding(graph, "storage_error");
    PyObject *mapped = translate ? PyObject_CallFunctionObjArgs(translate, connection, error, NULL) : NULL;
    if (mapped && PyExceptionInstance_Check(mapped)) {
        PyException_SetCause(mapped, Py_NewRef(error));
        PyErr_SetObject((PyObject *)Py_TYPE(mapped), mapped);
    } else if (mapped) PyErr_SetString(PyExc_TypeError, "Invalid native storage error mapping");
    Py_XDECREF(mapped); Py_DECREF(error);
}

static int fetch_sources(PtGraph *graph)
{
    if (stat_integer(graph, "native_storage_requests", 0) < 0) return -1;
    if (!graph->request_count) return 0;
    PyObject *getter = pt_graph_binding(graph, "get_client");
    PyObject *client = getter ? PyObject_CallNoArgs(getter) : NULL;
    PyObject *connection = client ? PyObject_GetAttrString(client, "connection") : NULL;
    PyObject *native_getter = connection ? pt_graph_binding(graph, "native_source_store") : NULL;
    PyObject *native = native_getter ? PyObject_CallOneArg(native_getter, client) : NULL;
    Py_ssize_t read_count = 0;
    PyObject *response = NULL;
    if (native && native != Py_None) {
        PtStore *store = pt_store_check(native);
        if (store) response = native_sources(graph, store, &read_count);
        if (!response) storage_error(graph, connection);
        else if (stat_integer(graph, "native_storage_requests", read_count) < 0) Py_CLEAR(response);
    } else if (native) {
        PyObject *batch = PyObject_CallMethod(connection, "batch", NULL);
        if (batch)
            for (Py_ssize_t i = 0; i < graph->request_count; ++i) {
                PtSourceRequest *request = &graph->requests[i];
                if (!request->expected) continue;
                PyObject *offset = PyObject_CallMethod(client, "_req", "OLLO",
                    request->metadata, (long long)request->range.start,
                    (long long)request->range.stop, batch);
                if (!offset) break;
                Py_ssize_t actual = PyLong_AsSsize_t(offset);
                Py_DECREF(offset);
                if (PyErr_Occurred() || actual != request->offset) {
                    if (!PyErr_Occurred())
                        PyErr_SetString(PyExc_ValueError, "Source metadata changed during request planning");
                    break;
                }
                ++read_count;
            }
        if (batch && !PyErr_Occurred())
            response = read_count ? PyObject_CallMethod(batch, "execute", NULL) : PyList_New(0);
        Py_XDECREF(batch);
    }
    Py_XDECREF(native); Py_XDECREF(connection); Py_XDECREF(client);
    PyObject *sequence = response ? PySequence_Fast(response, "Invalid database batch response") : NULL;
    Py_XDECREF(response);
    if (!sequence) return -1;
    if (PySequence_Fast_GET_SIZE(sequence) != read_count) {
        PyErr_SetString(PyExc_ValueError, "Database batch response count mismatch");
        Py_DECREF(sequence); return -1;
    }
    Py_ssize_t response_index = 0;
    for (Py_ssize_t i = 0; i < graph->request_count; ++i) {
        PtSourceRequest *request = &graph->requests[i];
        request->payload = request->expected
            ? Py_NewRef(PySequence_Fast_GET_ITEM(sequence, response_index++))
            : PyBytes_FromStringAndSize(NULL, 0);
        if (!request->payload) { Py_DECREF(sequence); return -1; }
        if (PyObject_GetBuffer(request->payload, &request->buffer, PyBUF_SIMPLE) < 0) {
            Py_DECREF(sequence); return -1;
        }
        if (request->buffer.len != request->expected) {
            PyErr_Format(PyExc_ValueError,
                "Truncated or corrupt saved column: expected %zd bytes, received %zd",
                request->expected, request->buffer.len);
            Py_DECREF(sequence); return -1;
        }
    }
    Py_DECREF(sequence);
    for (Py_ssize_t i = 0; i < graph->task_count; ++i) {
        PtTask *task = &graph->tasks[i];
        if (task->borrowed != 1) continue;
        PtSourceRequest *request = &graph->requests[task->request];
        task->output.data = request->buffer.buf;
        task->owner = Py_NewRef(request->payload);
        graph->borrowed_bytes += request->expected;
    }
    return 0;
}

static double source_value(const unsigned char *data, Py_ssize_t index, int type)
{
    if (type == 'B') return data[index] != 0;
    const unsigned char *p = data + index * 8;
    return type == 'N' ? (double)pt_storage_i64(p) : pt_storage_f64(p);
}

static void fill_array(PtArray out, double value)
{
    for (ptrdiff_t c = 0; c < out.columns; ++c) {
        if (!out.indices && out.row_stride == sizeof(double)
            && (uintptr_t)(out.data + c * out.column_stride) % sizeof(double) == 0) {
            double *PT_RESTRICT target = (double *)(out.data + c * out.column_stride);
            for (ptrdiff_t r = 0; r < out.rows; ++r) target[r] = value;
        } else
            for (ptrdiff_t r = 0; r < out.rows; ++r) pt_put(out, r, c, value);
    }
}

static int resample_column(PtRange target, PtArray out, PtRange source, PtColumn input,
                            int method, unsigned char *workspace)
{
    ptrdiff_t rows = (ptrdiff_t)(source.stop - source.start);
    if (!rows || !out.rows) return 0;
    if (method == 1 && pt_period_frequency(target.periodicity)
        > pt_period_frequency(source.periodicity)) {
        int64_t source_index = 0, next;
        if (pt_period_end(source.periodicity, source.start, &next) < 0) return -3;
        for (ptrdiff_t r = 0; r < out.rows; ++r) {
            int64_t day;
            if (pt_period_end(target.periodicity, target.start + r, &day) < 0) return -3;
            while (source_index <= rows && next <= day) {
                ++source_index;
                if (source_index > rows) break;
                if (pt_period_end(source.periodicity, source.start + source_index, &next) < 0)
                    return -3;
            }
            if (source_index > 0 && source_index <= rows)
                pt_put(out, r, 0, pt_get(input, (ptrdiff_t)source_index - 1));
        }
        return 0;
    }
    double *filled = (double *)workspace;
    ptrdiff_t *targets = (ptrdiff_t *)(filled + rows);
    ptrdiff_t *sources = targets + out.rows;
    ptrdiff_t count = 0;
    for (ptrdiff_t r = 0; r < out.rows; ++r) {
        int64_t day, ordinal, endpoint;
        if (pt_period_end(target.periodicity, target.start + r, &day) < 0
            || pt_period_ordinal(source.periodicity, day, &ordinal) < 0) return -3;
        if (ordinal >= source.start && ordinal < source.stop) {
            if (pt_period_end(source.periodicity, ordinal, &endpoint) < 0) return -3;
            if (endpoint == day) {
                targets[count] = r;
                sources[count++] = (ptrdiff_t)(ordinal - source.start);
            }
        }
    }
    if (!count) return method == 2 || method == 3 ? -5 : 0;
    if (method == 1 || method == 7 || method == 5 || method == 6) {
        double previous = pt_get(input, method == 1 ? 0 : rows - 1);
        for (ptrdiff_t i = 0; i < rows; ++i) {
            ptrdiff_t r = method == 1 ? i : rows - i - 1;
            double value = pt_get(input, r);
            if (!isnan(value)) previous = value;
            filled[r] = previous;
        }
    }
    if (method == 2 || method == 3) {
        double sum = 0, observations = 0, previous_sum = 0, previous_count = 0;
        ptrdiff_t next = 0;
        for (ptrdiff_t r = 0; r < rows && next < count; ++r) {
            double value = pt_get(input, r);
            if (!isnan(value)) sum += value;
            if (method == 3) {
                double observation = value / value;
                if (!isnan(observation)) observations += observation;
            }
            if (r == sources[next]) {
                double result = next ? sum - previous_sum : sum;
                if (method == 3 && next) result /= observations - previous_count;
                pt_put(out, targets[next], 0, result);
                previous_sum = sum; previous_count = observations; ++next;
            }
        }
    } else for (ptrdiff_t i = 0; i < count; ++i) {
        ptrdiff_t start = i ? sources[i - 1] + 1 : 0;
        double value;
        if (method == 1) value = filled[sources[i]];
        else if (method == 4) value = pt_get(input, sources[i]);
        else if (method == 7) value = filled[start];
        else if (method == 8) value = pt_get(input, start);
        else {
            ptrdiff_t stop = i + 1 < count ? sources[i] + 1 : rows;
            value = filled[start];
            for (ptrdiff_t r = start + 1; r < stop; ++r) {
                double x = filled[r];
                if (isnan(x) || (method == 5 ? x < value : x > value)) value = x;
            }
        }
        pt_put(out, targets[i], 0, value);
    }
    return 0;
}

static int saved_values(PtGraph *graph, PtTask *task, unsigned char *workspace)
{
    fill_array(task->output, NAN);
    if (!task->output.rows) return 0;
    PtSourceRequest *request = &graph->requests[task->request];
    Py_ssize_t length = request->expected / (request->type == 'B' ? 1 : 8);
    if (!length) return 0;
    if (task->range.periodicity == task->source_range.periodicity) {
        for (Py_ssize_t i = 0; i < length; ++i)
            pt_put(task->output, request->offset + i, 0,
                    source_value(request->buffer.buf, i, request->type));
    } else {
        ptrdiff_t rows = (ptrdiff_t)(task->source_range.stop - task->source_range.start);
        double *values = (double *)workspace;
        for (ptrdiff_t r = 0; r < rows; ++r) values[r] = NAN;
        for (Py_ssize_t i = 0; i < length; ++i)
            values[request->offset + i] = source_value(request->buffer.buf, i, request->type);
        int result = resample_column(task->range, task->output, task->source_range,
            (PtColumn){(const char *)values, sizeof(double)}, task->resampler,
            workspace + rows * sizeof(double));
        if (result < 0) return result;
        graph->source_copy_bytes += rows * (Py_ssize_t)sizeof(double);
    }
    graph->source_copy_bytes += length * (Py_ssize_t)sizeof(double);
    return 0;
}

static int pandas_values(PtGraphNode *node, PtTask *task, unsigned char *workspace)
{
    fill_array(task->output, NAN);
    ptrdiff_t *mapping = (ptrdiff_t *)workspace;
    for (ptrdiff_t r = 0; r < task->output.rows; ++r) {
        int64_t day, ordinal, endpoint;
        if (pt_period_end(task->range.periodicity, task->range.start + r, &day) < 0
            || pt_period_ordinal(node->source_range.periodicity, day, &ordinal) < 0) return -3;
        mapping[r] = -1;
        if (ordinal < node->source_range.start || ordinal >= node->source_range.stop) continue;
        if (pt_period_end(node->source_range.periodicity, ordinal, &endpoint) < 0) return -3;
        if (node->round || endpoint == day)
            mapping[r] = (ptrdiff_t)(ordinal - node->source_range.start);
    }
    for (ptrdiff_t c = 0; c < task->output.columns; ++c) {
        PtColumn source = {node->pandas.data + c * node->pandas.column_stride,
                            node->pandas.row_stride};
        for (ptrdiff_t r = 0; r < task->output.rows; ++r)
            if (mapping[r] >= 0) pt_put(task->output, r, c, pt_get(source, mapping[r]));
    }
    return 0;
}

static int native_task(PtGraph *graph, PtTask *task, double timestamp_scale)
{
    PtGraphNode *node = &graph->nodes[task->node];
    PtArray out = task->output;
    if (task->borrowed) return 0;
    PtColumn *inputs = (PtColumn *)graph->workspace;
    size_t input_size = ((size_t)(task->dependency_count + 1) * sizeof(*inputs) + 63) & ~(size_t)63;
    unsigned char *workspace = graph->workspace + input_size;
    size_t workspace_size = (size_t)graph->workspace_bytes - input_size;
    ptrdiff_t input_rows = out.rows;
    for (Py_ssize_t i = 0; i < task->dependency_count; ++i) {
        PtDependency *dependency = &task->dependencies[i];
        if (!dependency->active) { inputs[i] = (PtColumn){0}; continue; }
        PtArray source = graph->tasks[dependency->task].output;
        if (dependency->slot >= source.columns || !source.data) return -4;
        inputs[i] = (PtColumn){source.data + dependency->slot * source.column_stride,
                               source.row_stride};
        if (!i) input_rows = source.rows;
        else if (node->range_kind != PN_JOIN && source.rows != input_rows) return -4;
    }
    switch (node->kind) {
    case PN_CONSTANT:
        task->constant_rows = !task->pinned;
        fill_array(out, node->value);
        return 0;
    case PN_ORDINAL:
        for (ptrdiff_t c = 0; c < out.columns; ++c)
            for (ptrdiff_t r = 0; r < out.rows; ++r)
                pt_put(out, r, c, (double)(task->range.start + r));
        return 0;
    case PN_TIMESTAMP: case PN_DAYCOUNT: case PN_YEARFRAC: {
        if (node->kind == PN_TIMESTAMP && task->range.periodicity == 'H' && out.rows)
            return -4;
        int64_t previous;
        if (out.rows && pt_period_end(task->range.periodicity, task->range.start - 1, &previous) < 0)
            return -3;
        for (ptrdiff_t r = 0; r < out.rows; ++r) {
            int64_t day;
            if (pt_period_end(task->range.periodicity, task->range.start + r, &day) < 0)
                return -3;
            double value = node->kind == PN_TIMESTAMP
                ? (double)(day - 719163) * 86400 * timestamp_scale
                : node->kind == PN_DAYCOUNT ? (double)(day - previous)
                : pt_actual_actual(previous, day);
            for (ptrdiff_t c = 0; c < out.columns; ++c) pt_put(out, r, c, value);
            previous = day;
        }
        return 0;
    }
    case PN_SAVED: return saved_values(graph, task, workspace);
    case PN_PANDAS: return pandas_values(node, task, workspace);
    case PN_KERNEL: {
        PtKernel kernel = node->kernel;
        // Evaluate row-independent arithmetic once when every input is constant.
        // Pinned arrays can be exposed to Python and changed between tasks.
        if (kernel.mode == PT_REDUCTION && kernel.op >= PT_ADD && kernel.op <= PT_DIV
            && out.columns == 1 && out.rows > 1 && input_rows == out.rows
            && task->dependency_count) {
            Py_ssize_t i = 0;
            for (; i < task->dependency_count; ++i) {
                PtDependency *dep = &task->dependencies[i];
                if (!dep->active || !graph->tasks[dep->task].constant_rows) break;
            }
            if (i == task->dependency_count) {
                PtArray single = out;
                single.rows = 1;
                int status = pt_kernel_run(kernel, inputs, 1, task->dependency_count, single,
                                           (PtWorkspace){workspace, workspace_size, 0});
                if (status) return status;
                double value;
                memcpy(&value, out.data, sizeof(value));
                fill_array(out, value);
                task->constant_rows = !task->pinned;
                return 0;
            }
        }
        if (kernel.mode != PT_SCAN && !kernel.ascending && input_rows) {
            for (Py_ssize_t i = 0; i < task->dependency_count; ++i) {
                inputs[i].data += (input_rows - 1) * inputs[i].stride;
                inputs[i].stride = -inputs[i].stride;
            }
            out.data += (out.rows - 1) * out.row_stride;
            out.row_stride = -out.row_stride;
        }
        return pt_kernel_run(kernel, inputs, input_rows, task->dependency_count, out,
                              (PtWorkspace){workspace, workspace_size, 0});
    }
    case PN_ROLLING: {
        fill_array(out, NAN);
        ptrdiff_t *indices = (ptrdiff_t *)workspace;
        ptrdiff_t valid = 0;
        for (ptrdiff_t r = 0; r < input_rows; ++r) {
            int complete = 1;
            for (Py_ssize_t c = 0; c < task->dependency_count; ++c)
                if (isnan(pt_get(inputs[c], r))) { complete = 0; break; }
            if (complete) indices[valid++] = r;
        }
        if (valid < node->kernel.window) return 0;
        for (Py_ssize_t c = 0; c < task->dependency_count; ++c) inputs[c].indices = indices;
        out.indices = indices;
        out.row_offset = (ptrdiff_t)task->offset_rows;
        size_t used = ((size_t)input_rows * sizeof(*indices) + 15) & ~(size_t)15;
        return pt_kernel_run(node->kernel, inputs, valid, task->dependency_count, out,
                              (PtWorkspace){workspace + used, workspace_size - used, 0});
    }
    case PN_START:
        for (ptrdiff_t c = 0; c < out.columns; ++c)
            for (ptrdiff_t r = 0; r < out.rows; ++r) {
                int64_t source = r - task->offset_rows;
                pt_put(out, r, c, source < 0 ? NAN : pt_get(inputs[c], (ptrdiff_t)source));
            }
        return 0;
    case PN_FILLFIRST: {
        ptrdiff_t first = -1;
        for (ptrdiff_t r = 0; r <= task->offset_rows && r < input_rows; ++r) {
            int complete = 1;
            for (Py_ssize_t c = 0; c < task->dependency_count; ++c)
                if (isnan(pt_get(inputs[c], r))) { complete = 0; break; }
            if (complete) first = r;
        }
        for (ptrdiff_t c = 0; c < out.columns; ++c)
            for (ptrdiff_t r = 0; r < out.rows; ++r)
                pt_put(out, r, c, !r
                    ? first < 0 ? NAN : pt_get(inputs[c], first)
                    : pt_get(inputs[c], r + (ptrdiff_t)task->offset_rows));
        return 0;
    }
    case PN_FILL:
        for (ptrdiff_t c = 0; c < out.columns; ++c)
            for (ptrdiff_t r = 0; r < out.rows; ++r) {
                double value = pt_get(inputs[c], r);
                pt_put(out, r, c, isnan(value) ? node->value : value);
            }
        return 0;
    case PN_FFILL:
        for (ptrdiff_t c = 0; c < out.columns; ++c) {
            ptrdiff_t last = 0;
            double value = input_rows ? pt_get(inputs[c], 0) : NAN;
            for (ptrdiff_t r = 0; r < input_rows; ++r) {
                double current = pt_get(inputs[c], r);
                if (!isnan(current)) { value = current; last = r; }
                if (r >= task->offset_rows)
                    pt_put(out, r - (ptrdiff_t)task->offset_rows, c, value);
            }
            if (node->leave_end)
                for (ptrdiff_t r = last + 1; r < input_rows; ++r)
                    if (r >= task->offset_rows)
                        pt_put(out, r - (ptrdiff_t)task->offset_rows, c, NAN);
        }
        return 0;
    case PN_JOIN: {
        ptrdiff_t offset = 0;
        for (Py_ssize_t i = 0; i < task->dependency_count; ++i)
            if (task->dependencies[i].active) {
                PtDependency dependency = task->dependencies[i];
                ptrdiff_t rows = (ptrdiff_t)(dependency.range.stop - dependency.range.start);
                if (rows > out.rows - offset) return -4;
                for (ptrdiff_t r = 0; r < rows; ++r) pt_put(out, offset + r, 0, pt_get(inputs[i], r));
                offset += rows;
            }
        return offset == out.rows ? 0 : -4;
    }
    case PN_PERIOD:
        if (task->dependency_count != 1) return -4;
        if (task->range.start == task->dependencies[0].range.start
            && task->range.stop == task->dependencies[0].range.stop
            && task->range.periodicity == task->dependencies[0].range.periodicity
            && task->dependencies[0].resampler == 1) {
            for (ptrdiff_t r = 0; r < out.rows; ++r) pt_put(out, r, 0, pt_get(inputs[0], r));
            return 0;
        }
        fill_array(out, NAN);
        return resample_column(task->range, out, task->dependencies[0].range,
            inputs[0], task->dependencies[0].resampler, workspace);
    default: return -1;
    }
}

static int default_result(PtGraph *graph, PtGraphNode *node, int result, int errors,
                           PyObject *source, PyObject *destination)
{
    if (result < 0) {
        PyErr_SetString(result == -5 ? PyExc_IndexError : PyExc_ValueError, result == -2
            ? "Invalid native operation window or column count"
            : result == -3 ? "Native operation exceeds supported calendar bounds"
            : result == -4 ? "Native operation input shape mismatch"
            : result == -5 ? "Resampling ranges have no common period endpoints"
            : "Unsupported native operation or insufficient workspace");
        return -1;
    }
    if (result > 0) {
        PyObject *repair = pt_graph_binding(graph, "rank_compatibility");
        PyObject *value = repair && source ? PyObject_CallFunction(repair, "OOsd",
            source, destination, pt_op_name(node->kernel.op), node->kernel.argument) : NULL;
        if (!value) return -1;
        Py_DECREF(value);
    }
    if (errors) {
        int flags = (errors & FE_DIVBYZERO ? 1 : 0) | (errors & FE_OVERFLOW ? 2 : 0)
            | (errors & FE_UNDERFLOW ? 4 : 0) | (errors & FE_INVALID ? 8 : 0);
        PyObject *handler = pt_graph_binding(graph, "handle_errors");
        PyObject *value = handler ? PyObject_CallFunction(handler, "is", flags,
            node->kind == PN_KERNEL || node->kind == PN_ROLLING
                ? pt_op_name(node->kernel.op) : "resample") : NULL;
        if (!value) return -1;
        Py_DECREF(value);
    }
    return 0;
}

static PyObject *column_values(PtGraph *graph, PyObject *column, const char *name)
{
    PyObject *value = PyObject_GetAttrString(column, name);
    PyObject *convert = pt_graph_binding(graph, "column_values");
    PyObject *result = value && convert ? PyObject_CallOneArg(convert, value) : NULL;
    Py_XDECREF(value);
    return result;
}

static double timestamp_scale(PtGraph *graph, PtTask *task, PtGraphNode *node)
{
    if (node->kind != PN_TIMESTAMP) return 1;
    PyObject *scales = pt_graph_binding(graph, "timestamp_scales");
    char code[] = {(char)task->range.periodicity, 0};
    PyObject *value = scales ? PyDict_GetItemString(scales, code) : NULL;
    if (!value) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "Missing timestamp resolution");
        return -1;
    }
    return PyFloat_AsDouble(value);
}

/* Default superclass operations consume the parent's already-computed buffers. */
PyObject *pt_operate_column(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *column, *bindings;
    const char *kind;
    if (!PyArg_ParseTuple(args, "OsO:operate_column", &column, &kind, &bindings)) return NULL;
    if (!PyDict_Check(bindings)) {
        PyErr_SetString(PyExc_TypeError, "Column bindings must be a dict"); return NULL;
    }
    int pandas = !strcmp(kind, "pandas"), period = !strcmp(kind, "period");
    int join = !strcmp(kind, "join"), start = !strcmp(kind, "start");
    int first = !strcmp(kind, "fillfirst"), forward = !strcmp(kind, "ffill");
    int rolling = !strcmp(kind, "rolling");
    if (!pandas && !period && !join && !start && !first && !forward && !rolling
        && strcmp(kind, "fill") && strcmp(kind, "kernel") && strcmp(kind, "reduction")
        && strcmp(kind, "coalesce") && strcmp(kind, "divlast") && strcmp(kind, "sublast")) {
        PyErr_SetString(PyExc_ValueError, "Unknown built-in Column operation"); return NULL;
    }
    PyObject *range = PyObject_GetAttrString(column, "range_"), *source = NULL;
    PyObject *destination = NULL, *columns = NULL, *result = NULL;
    Py_buffer input_buffer = {0}, output_buffer = {0}, *buffers = NULL;
    PtArray matrix = {0};
    PtGraphNode node = {.column = column};
    PtTask task = {0}, *inputs = NULL;
    PtGraph graph = {.bindings = bindings, .nodes = &node};
    Py_ssize_t count = 0, input_rows = 0;
    if (!range || range == Py_None || pt_graph_range(range, &task.range) < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_AssertionError, "Column range is not set");
        goto done;
    }
    if (period || join) {
        PyObject *value = PyObject_GetAttrString(column, "inputs");
        columns = value ? PySequence_Tuple(value) : NULL;
        Py_XDECREF(value);
        if (!columns) goto done;
        count = PyTuple_GET_SIZE(columns);
        if (period && count != 1) {
            PyErr_SetString(PyExc_ValueError, "Periodicity columns require one input"); goto done;
        }
    } else if (!pandas) {
        source = column_values(&graph, column, "input_values");
        if (!source || pt_array_acquire(source, &input_buffer, &matrix, 0) < 0) goto done;
        count = (Py_ssize_t)matrix.columns;
        input_rows = (Py_ssize_t)matrix.rows;
    }
    const char *output = pandas || start || first || rolling || !strcmp(kind, "kernel")
        || !strcmp(kind, "divlast") || !strcmp(kind, "sublast") ? "group_values" : "values";
    destination = PyObject_GetAttrString(column, output);
    if (!destination || pt_array_acquire(destination, &output_buffer, &task.output, 1) < 0)
        goto done;
    if (task.output.rows != task.range.stop - task.range.start) {
        PyErr_SetString(PyExc_ValueError, "Column output does not match its range"); goto done;
    }
    node.column_count = (Py_ssize_t)task.output.columns;
    if (pt_graph_initialize_node(&graph, 0, kind) < 0) goto done;
    if (node.kind == PN_CALLBACK || node.kind == PN_SAVED || node.kind == PN_GENERATOR) {
        PyErr_SetString(PyExc_NotImplementedError, "Operation requires a Python callable adapter");
        goto done;
    }
    inputs = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*inputs));
    buffers = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*buffers));
    task.dependencies = PyMem_Calloc((size_t)(count ? count : 1), sizeof(*task.dependencies));
    if (!inputs || !buffers || !task.dependencies) { PyErr_NoMemory(); goto done; }
    graph.tasks = inputs;
    task.dependency_count = count;
    int64_t total_rows = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PtDependency *dependency = &task.dependencies[i];
        dependency->task = i;
        dependency->active = 1;
        dependency->resampler = 1;
        if (columns) {
            PyObject *input = PyTuple_GET_ITEM(columns, i);
            PyObject *input_range = PyObject_GetAttrString(input, "range_");
            if (!input_range) goto done;
            dependency->active = input_range != Py_None;
            if (period && !dependency->active) {
                Py_DECREF(input_range);
                PyErr_SetString(PyExc_AssertionError, "Column input range is not set"); goto done;
            }
            int error = dependency->active ? pt_graph_range(input_range, &dependency->range) : 0;
            Py_DECREF(input_range);
            if (error < 0) goto done;
            if (!dependency->active) continue;
            PyObject *value = column_values(&graph, input, "values");
            error = value ? pt_array_acquire(value, &buffers[i], &inputs[i].output, 0) : -1;
            Py_XDECREF(value);
            if (error < 0) goto done;
            if (inputs[i].output.columns != 1
                || inputs[i].output.rows != dependency->range.stop - dependency->range.start) {
                PyErr_SetString(PyExc_ValueError, "Column input does not match its range"); goto done;
            }
            dependency->resampler = pt_graph_resampler(input);
            if (dependency->resampler < 0) goto done;
            if (inputs[i].output.rows > INT64_MAX - total_rows) {
                PyErr_SetString(PyExc_OverflowError, "Joined column length overflow"); goto done;
            }
            total_rows += inputs[i].output.rows;
            if (inputs[i].output.rows > input_rows) input_rows = (Py_ssize_t)inputs[i].output.rows;
        } else {
            inputs[i].output = matrix;
            inputs[i].output.data += i * matrix.column_stride;
            inputs[i].output.columns = 1;
            dependency->range = task.range;
        }
    }
    if (pandas) {
        input_rows = node.pandas.rows > task.output.rows
            ? (Py_ssize_t)node.pandas.rows : (Py_ssize_t)task.output.rows;
    } else if (period || join) {
        if (task.output.columns != 1 || (join && total_rows != task.output.rows)) {
            PyErr_SetString(PyExc_ValueError, "Column input and output shapes differ"); goto done;
        }
    } else {
        ptrdiff_t expected_columns = node.kind == PN_KERNEL || node.kind == PN_ROLLING
            ? node.kernel.mode == PT_REDUCTION || node.kernel.op == PT_COV || node.kernel.op == PT_COR
                ? 1 : node.kernel.op == PT_DIV_LAST || node.kernel.op == PT_SUB_LAST
                ? matrix.columns - 1 : matrix.columns : matrix.columns;
        if (task.output.columns != expected_columns
            || ((node.kind == PN_KERNEL || node.kind == PN_ROLLING)
                && (node.kernel.mode < PT_ELEMENT || node.kernel.mode > PT_ROLLING))) {
            PyErr_SetString(PyExc_ValueError, "Column input and output shapes differ"); goto done;
        }
        if (start || first || forward || rolling) {
            task.offset_rows = pt_graph_integer(column, start ? "offset" : "lookback");
            if (PyErr_Occurred()) goto done;
            if (first && task.offset_rows < 0) {
                if (task.offset_rows == INT64_MIN) {
                    PyErr_SetString(PyExc_OverflowError, "Column lookback overflow"); goto done;
                }
                task.offset_rows = -task.offset_rows;
            }
            int64_t expected;
            if (start) {
                if (task.offset_rows < task.output.rows - INT64_MAX) {
                    PyErr_SetString(PyExc_OverflowError, "Column start offset overflow"); goto done;
                }
                expected = task.offset_rows >= task.output.rows
                    ? 0 : task.output.rows - task.offset_rows;
            } else {
                if (task.offset_rows < 0 || task.offset_rows > INT64_MAX - task.output.rows) {
                    PyErr_SetString(PyExc_ValueError, "Invalid column lookback"); goto done;
                }
                expected = task.output.rows + task.offset_rows;
            }
            if (expected < 0 || expected != input_rows) {
                PyErr_SetString(PyExc_ValueError, "Column history does not match its inputs"); goto done;
            }
        } else if (input_rows != task.output.rows) {
            PyErr_SetString(PyExc_ValueError, "Column input and output lengths differ"); goto done;
        }
    }
    ptrdiff_t width = count > node.column_count ? count : node.column_count;
    size_t workspace = pt_workspace_size(input_rows, width);
    Py_ssize_t indices_bytes, inputs_bytes;
    if (pt_size_product(input_rows, sizeof(ptrdiff_t), &indices_bytes) < 0
        || pt_size_product(count + 1, sizeof(PtColumn), &inputs_bytes) < 0) goto done;
    if (inputs_bytes > PY_SSIZE_T_MAX - 256
        || indices_bytes > PY_SSIZE_T_MAX - inputs_bytes - 256) {
        PyErr_SetString(PyExc_OverflowError, "Column workspace overflow"); goto done;
    }
    size_t extra = (size_t)indices_bytes + (size_t)inputs_bytes + 256;
    if (workspace == SIZE_MAX
        || workspace > (size_t)PY_SSIZE_T_MAX - extra) {
        PyErr_SetString(PyExc_OverflowError, "Column workspace overflow"); goto done;
    }
    graph.workspace_bytes = (Py_ssize_t)(workspace + extra);
    graph.workspace = PyMem_RawMalloc((size_t)graph.workspace_bytes);
    if (!graph.workspace) { PyErr_NoMemory(); goto done; }
    double scale = timestamp_scale(&graph, &task, &node);
    if (PyErr_Occurred()) goto done;
    int code, errors;
    Py_BEGIN_ALLOW_THREADS
    feclearexcept(FE_ALL_EXCEPT);
    code = native_task(&graph, &task, scale);
    errors = fetestexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW);
    Py_END_ALLOW_THREADS
    if (default_result(&graph, &node, code, errors, source, destination) == 0)
        result = Py_NewRef(Py_None);
done:
    if (buffers)
        for (Py_ssize_t i = 0; i < count; ++i)
            if (buffers[i].obj) PyBuffer_Release(&buffers[i]);
    if (input_buffer.obj) PyBuffer_Release(&input_buffer);
    if (output_buffer.obj) PyBuffer_Release(&output_buffer);
    if (node.pandas_buffer.obj) PyBuffer_Release(&node.pandas_buffer);
    Py_XDECREF(node.pandas_owner); Py_XDECREF(node.metadata); Py_XDECREF(node.data_key);
    Py_XDECREF(range); Py_XDECREF(source); Py_XDECREF(destination); Py_XDECREF(columns);
    PyMem_Free(inputs); PyMem_Free(buffers); PyMem_Free(task.dependencies);
    PyMem_RawFree(graph.workspace);
    return result;
}

PyObject *pt_generate(PyObject *module, PyObject *args)
{
    (void)module;
    const char *kind;
    PyObject *range, *destination, *bindings;
    double value = 0;
    if (!PyArg_ParseTuple(args, "sOOO|d:generate", &kind, &range, &destination, &bindings, &value))
        return NULL;
    if (!PyDict_Check(bindings)) {
        PyErr_SetString(PyExc_TypeError, "Generator bindings must be a dict"); return NULL;
    }
    PtGraphNode node = {.value = value};
    node.kind = !strcmp(kind, "constant") ? PN_CONSTANT
        : !strcmp(kind, "ordinal") ? PN_ORDINAL
        : !strcmp(kind, "timestamp") ? PN_TIMESTAMP
        : !strcmp(kind, "daycount") ? PN_DAYCOUNT
        : !strcmp(kind, "yearfrac") ? PN_YEARFRAC : PN_CALLBACK;
    if (node.kind == PN_CALLBACK) {
        PyErr_SetString(PyExc_ValueError, "Unknown deterministic generator"); return NULL;
    }
    PtTask task = {0};
    Py_buffer buffer = {0};
    PtGraph graph = {.bindings = bindings, .nodes = &node, .workspace_bytes = 256};
    PyObject *result = NULL;
    if (pt_graph_range(range, &task.range) < 0
        || pt_array_acquire(destination, &buffer, &task.output, 1) < 0) goto done;
    if (task.output.rows != task.range.stop - task.range.start) {
        PyErr_SetString(PyExc_ValueError, "Generator output does not match its range"); goto done;
    }
    if (!task.output.rows || !task.output.columns) {
        result = Py_NewRef(Py_None); goto done;
    }
    graph.workspace = PyMem_RawMalloc(256);
    if (!graph.workspace) { PyErr_NoMemory(); goto done; }
    double scale = timestamp_scale(&graph, &task, &node);
    if (PyErr_Occurred()) goto done;
    int code, errors;
    Py_BEGIN_ALLOW_THREADS
    feclearexcept(FE_ALL_EXCEPT);
    code = native_task(&graph, &task, scale);
    errors = fetestexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW);
    Py_END_ALLOW_THREADS
    if (default_result(&graph, &node, code, errors, NULL, destination) == 0)
        result = Py_NewRef(Py_None);
done:
    if (buffer.obj) PyBuffer_Release(&buffer);
    PyMem_RawFree(graph.workspace);
    return result;
}

static int expose_task(PtGraph *graph, PtTask *task)
{
    if (task->array) return 0;
    Py_ssize_t offset = task->direct || (!task->pinned && !task->borrowed) ? task->offset : 0;
    task->array = pt_graph_array(graph, task->owner, task->output, offset);
    task->range_object = pt_graph_range_object(graph, task->range);
    if (!task->array || !task->range_object) return -1;
    PtGraphNode *node = &graph->nodes[task->node];
    PyObject *outputs = PyObject_GetAttrString(node->group, "outputs");
    PyObject *methods = pt_graph_binding(graph, "resamplers");
    PyObject *method = methods ? PySequence_GetItem(methods, task->resampler) : NULL;
    PyObject *key = method ? PyTuple_Pack(2, task->range_object, method) : NULL;
    int result = outputs && key ? PyDict_SetItem(outputs, key, task->array) : -1;
    Py_XDECREF(outputs); Py_XDECREF(method); Py_XDECREF(key);
    return result;
}

static int expose_context(PtGraph *graph, PtTask *task)
{
    if (expose_task(graph, task) < 0) return -1;
    PtGraphNode *node = &graph->nodes[task->node];
    PyObject *inputs = task->callback_inputs ? Py_NewRef(task->callback_inputs)
        : PyList_New(task->dependency_count);
    PyObject *copy = pt_graph_binding(graph, "copy");
    PyObject *methods = pt_graph_binding(graph, "resamplers");
    if (!inputs || !copy || !methods) { Py_XDECREF(inputs); return -1; }
    for (Py_ssize_t i = 0; i < task->dependency_count; ++i) {
        PtDependency *dependency = &task->dependencies[i];
        PyObject *column = task->callback_inputs ? Py_NewRef(PyList_GET_ITEM(inputs, i))
            : PyObject_CallOneArg(copy, dependency->column);
        if (!column) { Py_DECREF(inputs); return -1; }
        if (!task->callback_inputs) PyList_SET_ITEM(inputs, i, Py_NewRef(column));
        if (PyObject_SetAttrString(column, "resampler",
            PyList_GET_ITEM(methods, dependency->resampler)) < 0) {
            Py_DECREF(column); Py_DECREF(inputs); return -1;
        }
        if (dependency->active) {
            PtTask *upstream = &graph->tasks[dependency->task];
            if (expose_task(graph, upstream) < 0
                || PyObject_SetAttrString(column, "range_", upstream->range_object) < 0) {
                Py_DECREF(column); Py_DECREF(inputs); return -1;
            }
        } else if (PyObject_SetAttrString(column, "range_", Py_None) < 0) {
            Py_DECREF(column); Py_DECREF(inputs); return -1;
        }
        Py_DECREF(column);
    }
    PyObject *closed = PyObject_GetAttrString(node->group, "closed_inputs");
    int error = !closed || PyDict_SetItem(closed, task->range_object, inputs) < 0
        || PyObject_SetAttrString(node->column, "range_", task->range_object) < 0
        || PyObject_SetAttrString(node->column, "resampler",
            PyList_GET_ITEM(methods, task->resampler)) < 0;
    Py_XDECREF(closed); Py_DECREF(inputs);
    if (error) return -1;
    if (node->range_kind == PN_START) {
        PyObject *offset = PyLong_FromLongLong(task->offset_rows);
        error = !offset || PyObject_SetAttrString(node->column, "offset", offset) < 0;
        Py_XDECREF(offset);
    } else if (node->range_kind == PN_ROLLING || node->range_kind == PN_FILLFIRST) {
        PyObject *lookback = PyLong_FromLongLong(node->range_kind == PN_FILLFIRST
            ? -task->offset_rows : task->offset_rows);
        error = !lookback || PyObject_SetAttrString(node->column, "lookback", lookback) < 0;
        Py_XDECREF(lookback);
    }
    return error ? -1 : 0;
}

static int callback_task(PtGraph *graph, PtTask *task)
{
    if (expose_context(graph, task) < 0) return -1;
    PtGraphNode *node = &graph->nodes[task->node];
    PyObject *callback = pt_graph_binding(graph, "compute_callback");
    PyObject *result = callback ? PyObject_CallOneArg(callback, node->column) : NULL;
    if (!result) return -1;
    PtArray output;
    Py_buffer buffer = {0};
    if (pt_array_acquire(result, &buffer, &output, node->kind == PN_SAVED) < 0) {
        Py_DECREF(result); return -1;
    }
    if (output.rows != task->output.rows || output.columns != task->output.columns) {
        PyBuffer_Release(&buffer); Py_DECREF(result);
        PyErr_SetString(PyExc_ValueError, "Custom compute returned an incompatible output shape");
        return -1;
    }
    if (result != task->array) {
        if (task->external_buffer.obj) PyBuffer_Release(&task->external_buffer);
        task->external_buffer = buffer;
        task->output = output;
        Py_SETREF(task->owner, Py_NewRef(result));
        Py_SETREF(task->array, result);
    } else { PyBuffer_Release(&buffer); Py_DECREF(result); }
    return 0;
}

static void operation_context(PtGraphNode *node)
{
    if (!PyErr_ExceptionMatches(PyExc_Exception)) return;
    PyObject *cause = PyErr_GetRaisedException();
    PyObject *name = PyObject_GetAttrString(node->column, "name");
    PyObject *header = PyObject_GetAttrString(node->column, "header");
    if (!name || !header) {
        Py_XDECREF(name); Py_XDECREF(header);
        PyErr_SetRaisedException(cause);
        return;
    }
    PyObject *message = PyUnicode_FromFormat("Unable to operate %S (%S)", name, header);
    Py_DECREF(name); Py_DECREF(header);
    PyObject *error = message ? PyObject_CallOneArg(PyExc_ValueError, message) : NULL;
    Py_XDECREF(message);
    if (!error) { Py_XDECREF(cause); return; }
    PyException_SetCause(error, cause);
    PyErr_SetRaisedException(error);
}

static int repair_rank_ties(PtGraph *graph, PtTask *task)
{
    PtGraphNode *node = &graph->nodes[task->node];
    Py_ssize_t rows = task->output.rows, columns = task->dependency_count;
    Py_ssize_t elements, bytes;
    if (pt_size_product(rows, columns, &elements) < 0
        || pt_size_product(elements, sizeof(double), &bytes) < 0) return -1;
    PyObject *owner = pt_buffer_new(bytes);
    if (!owner) return -1;
    PtArray input = {(char *)((PtBuffer *)owner)->data, rows, columns,
                      sizeof(double), rows * (Py_ssize_t)sizeof(double)};
    for (Py_ssize_t c = 0; c < columns; ++c) {
        PtDependency dependency = task->dependencies[c];
        PtArray source = graph->tasks[dependency.task].output;
        PtColumn column = {source.data + dependency.slot * source.column_stride,
                            source.row_stride};
        for (Py_ssize_t r = 0; r < rows; ++r) pt_put(input, r, c, pt_get(column, r));
    }
    PyObject *source = pt_graph_array(graph, owner, input, 0);
    PyObject *output = pt_graph_array(graph, task->owner, task->output,
        task->pinned ? 0 : task->offset);
    PyObject *adapter = pt_graph_binding(graph, "rank_compatibility");
    PyObject *result = source && output && adapter ? PyObject_CallFunction(adapter, "OO sd",
        source, output, pt_op_name(node->kernel.op), node->kernel.argument) : NULL;
    Py_XDECREF(source); Py_XDECREF(output); Py_DECREF(owner);
    if (!result) return -1;
    Py_DECREF(result);
    return stat_integer(graph, "rank_compatibility_bytes",
        (Py_ssize_t)(PyDict_GetItemString(graph->stats, "rank_compatibility_bytes")
            ? PyLong_AsSsize_t(PyDict_GetItemString(graph->stats, "rank_compatibility_bytes")) : 0)
        + bytes);
}

int pt_graph_execute(PtGraph *graph)
{
    double started = pt_graph_clock(graph);
    if (PyErr_Occurred() || fetch_sources(graph) < 0) return -1;
    double loaded = pt_graph_clock(graph), callback_seconds = 0;
    PyObject *scales = pt_graph_binding(graph, "timestamp_scales");
    if (!scales) return -1;
    for (Py_ssize_t i = 0; i < graph->schedule_count; ++i) {
        PtTask *task = &graph->tasks[graph->schedule[i]];
        PtGraphNode *node = &graph->nodes[task->node];
        if (PyErr_CheckSignals() < 0) return -1;
        if (node->kind == PN_CALLBACK || node->kind == PN_GENERATOR || node->kind == PN_RANDOM
            || node->custom_compute) {
            double before = pt_graph_clock(graph);
            if (PyErr_Occurred()) return -1;
            int result;
            if (node->kind == PN_RANDOM) {
                if (expose_task(graph, task) < 0) return -1;
                PyObject *random = pt_graph_binding(graph, "random_values");
                PyObject *value = random ? PyObject_CallOneArg(random, task->array) : NULL;
                result = value ? 0 : -1;
                Py_XDECREF(value);
            } else result = callback_task(graph, task);
            if (result < 0) { operation_context(node); return -1; }
            double after = pt_graph_clock(graph);
            if (PyErr_Occurred()) return -1;
            callback_seconds += after - before;
            if (!node->custom_compute || node->kind != PN_SAVED) continue;
        }
        {
            int result, errors;
            double timestamp_scale = 1;
            if (node->kind == PN_TIMESTAMP) {
                char code[] = {(char)task->range.periodicity, 0};
                PyObject *scale = PyDict_GetItemString(scales, code);
                if (!scale) {
                    PyErr_SetString(PyExc_ValueError, "Missing timestamp resolution");
                    return -1;
                }
                timestamp_scale = PyFloat_AsDouble(scale);
                if (PyErr_Occurred()) return -1;
            }
            Py_BEGIN_ALLOW_THREADS
            feclearexcept(FE_ALL_EXCEPT);
            result = native_task(graph, task, timestamp_scale);
            errors = fetestexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW);
            Py_END_ALLOW_THREADS
            if (result < 0) {
                PyErr_SetString(result == -5 ? PyExc_IndexError : PyExc_ValueError, result == -2
                    ? "Invalid native operation window or column count"
                    : result == -3 ? "Native operation exceeds supported calendar bounds"
                    : result == -4 ? "Native operation input shape mismatch"
                    : result == -5 ? "Resampling ranges have no common period endpoints"
                    : "Unsupported native operation or insufficient workspace");
                operation_context(node);
                return -1;
            }
            if (result > 0 && repair_rank_ties(graph, task) < 0) {
                operation_context(node);
                return -1;
            }
            if (errors) {
                int flags = (errors & FE_DIVBYZERO ? 1 : 0) | (errors & FE_OVERFLOW ? 2 : 0)
                    | (errors & FE_UNDERFLOW ? 4 : 0) | (errors & FE_INVALID ? 8 : 0);
                PyObject *handler = pt_graph_binding(graph, "handle_errors");
                PyObject *value = handler ? PyObject_CallFunction(handler, "is", flags,
                    node->kind == PN_KERNEL || node->kind == PN_ROLLING
                        ? pt_op_name(node->kernel.op) : "resample") : NULL;
                if (!value) { operation_context(node); return -1; }
                Py_DECREF(value);
            }
            if (task->pinned && expose_context(graph, task) < 0) return -1;
        }
    }
    Py_ssize_t rows = (Py_ssize_t)(graph->range.stop - graph->range.start);
    Py_ssize_t root_count = PyList_GET_SIZE(graph->stack);
    char *result = (char *)((PtBuffer *)graph->result_owner)->data;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < root_count; ++i) {
        PtTask *task = &graph->tasks[graph->roots[i]];
        if (task->direct) continue;
        PtColumn column = {task->output.data + graph->root_slots[i] * task->output.column_stride,
                            task->output.row_stride};
        char *destination = result + i * rows * (Py_ssize_t)sizeof(double);
        if (column.stride == sizeof(double)) memcpy(destination, column.data, (size_t)rows * sizeof(double));
        else for (Py_ssize_t r = 0; r < rows; ++r) {
            double value = pt_get(column, r);
            memcpy(destination + r * sizeof(double), &value, sizeof(value));
        }
        graph->final_copy_bytes += rows * (Py_ssize_t)sizeof(double);
    }
    Py_END_ALLOW_THREADS
    double finished = pt_graph_clock(graph);
    Py_ssize_t read_count = 0;
    for (Py_ssize_t i = 0; i < graph->request_count; ++i)
        if (graph->requests[i].expected) ++read_count;
    if (PyErr_Occurred()
        || stat_integer(graph, "graph_nodes", graph->node_count) < 0
        || stat_integer(graph, "logical_columns", graph->column_count) < 0
        || stat_integer(graph, "tasks", graph->schedule_count) < 0
        || stat_integer(graph, "unique_requests", read_count) < 0
        || stat_integer(graph, "scratch_bytes", graph->scratch_bytes) < 0
        || stat_integer(graph, "workspace_bytes", graph->workspace_bytes) < 0
        || stat_integer(graph, "result_bytes", graph->result_bytes) < 0
        || stat_integer(graph, "callback_buffer_bytes", graph->callback_bytes) < 0
        || stat_integer(graph, "borrowed_bytes", graph->borrowed_bytes) < 0
        || stat_integer(graph, "source_copy_bytes", graph->source_copy_bytes) < 0
        || stat_integer(graph, "final_copy_bytes", graph->final_copy_bytes) < 0
        || pt_graph_stat_seconds(graph, "io_seconds", loaded - started) < 0
        || pt_graph_stat_seconds(graph, "callback_seconds", callback_seconds) < 0
        || pt_graph_stat_seconds(graph, "execution_seconds", finished - loaded) < 0) return -1;
    return 0;
}
