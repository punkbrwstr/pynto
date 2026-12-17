#include "graph.h"
#include <limits.h>

typedef struct { Py_ssize_t offset, size; } FreeBlock;

static int aligned_size(Py_ssize_t size, Py_ssize_t *aligned)
{
    if (size < 0 || size > PY_SSIZE_T_MAX - 63) {
        PyErr_SetString(PyExc_OverflowError, "Aligned column storage overflow");
        return -1;
    }
    *aligned = (size + 63) & ~(Py_ssize_t)63;
    return 0;
}

static int is_callback(PtGraphNode *node)
{
    return node->kind == PN_CALLBACK || node->kind == PN_GENERATOR || node->custom_compute;
}

static int host_little_endian(void)
{
    const uint16_t one = 1;
    return *(const unsigned char *)&one;
}

static int source_requests(PtGraph *graph)
{
    PyObject *unique = PyDict_New();
    if (!unique) return -1;
    graph->requests = PyMem_Calloc((size_t)(graph->task_count ? graph->task_count : 1),
                                   sizeof(*graph->requests));
    if (!graph->requests) { Py_DECREF(unique); PyErr_NoMemory(); return -1; }
    for (Py_ssize_t i = 0; i < graph->schedule_count; ++i) {
        PtTask *task = &graph->tasks[graph->schedule[i]];
        PtGraphNode *node = &graph->nodes[task->node];
        if (node->kind != PN_SAVED || task->range.start == task->range.stop) continue;
        PtRange source = task->range;
        if (source.periodicity != node->source_range.periodicity
            && pt_range_change(source, node->source_range.periodicity, &source) < 0) {
            PyErr_SetString(PyExc_OverflowError, "Saved input range exceeds calendar bounds");
            goto failed;
        }
        task->source_range = source;
        PyObject *key = Py_BuildValue("(OLL)", node->data_key,
            (long long)source.start, (long long)source.stop);
        if (!key) goto failed;
        PyObject *existing = PyDict_GetItemWithError(unique, key);
        if (existing) task->request = PyLong_AsSsize_t(existing);
        else if (!PyErr_Occurred()) {
            Py_ssize_t index = graph->request_count++;
            PtSourceRequest *request = &graph->requests[index];
            request->key = Py_NewRef(node->data_key);
            request->metadata = Py_NewRef(node->metadata);
            request->range = source;
            request->type = node->source_type;
            int64_t first = source.start > node->source_range.start
                ? source.start : node->source_range.start;
            int64_t stop = source.stop < node->source_range.stop
                ? source.stop : node->source_range.stop;
            Py_ssize_t length = stop > first ? (Py_ssize_t)(stop - first) : 0;
            if (pt_size_product(length, node->source_type == 'B' ? 1 : 8,
                                 &request->expected) < 0) {
                Py_DECREF(key); goto failed;
            }
            request->offset = length ? (Py_ssize_t)(first - source.start) : -1;
            PyObject *value = PyLong_FromSsize_t(index);
            int error = !value || PyDict_SetItem(unique, key, value) < 0;
            Py_XDECREF(value);
            if (error) { Py_DECREF(key); goto failed; }
            task->request = index;
        }
        Py_DECREF(key);
        if (PyErr_Occurred()) goto failed;
    }
    Py_DECREF(unique);
    return 0;
failed:
    Py_DECREF(unique);
    return -1;
}

int pt_graph_allocate(PtGraph *graph)
{
    Py_ssize_t root_count = PyList_GET_SIZE(graph->stack);
    Py_ssize_t rows = (Py_ssize_t)(graph->range.stop - graph->range.start), elements;
    if (pt_size_product(rows, root_count, &elements) < 0
        || pt_size_product(elements, sizeof(double), &graph->result_bytes) < 0)
        return -1;
    Py_ssize_t *first_roots = PyMem_Malloc((size_t)(graph->task_count ? graph->task_count : 1)
                                          * sizeof(*first_roots));
    Py_ssize_t *root_counts = PyMem_Calloc((size_t)(graph->task_count ? graph->task_count : 1),
                                          sizeof(*root_counts));
    unsigned char *contiguous = PyMem_Malloc((size_t)(graph->task_count ? graph->task_count : 1));
    FreeBlock *free_blocks = PyMem_Calloc((size_t)(graph->task_count + 1), sizeof(*free_blocks));
    Py_ssize_t *expirations = PyMem_Malloc((size_t)(graph->schedule_count + 2) * sizeof(*expirations));
    Py_ssize_t *next_expiry = PyMem_Malloc((size_t)(graph->task_count ? graph->task_count : 1)
                                          * sizeof(*next_expiry));
    if (!first_roots || !root_counts || !contiguous || !free_blocks || !expirations || !next_expiry) {
        PyErr_NoMemory(); goto failed;
    }
    for (Py_ssize_t i = 0; i < graph->task_count; ++i) first_roots[i] = -1;
    memset(contiguous, 1, (size_t)graph->task_count);
    for (Py_ssize_t i = 0; i < graph->schedule_count + 2; ++i) expirations[i] = -1;
    for (Py_ssize_t i = 0; i < graph->schedule_count; ++i) {
        PtTask *task = &graph->tasks[graph->schedule[i]];
        PtGraphNode *node = &graph->nodes[task->node];
        if (pt_size_product((Py_ssize_t)(task->range.stop - task->range.start),
                             node->column_count, &elements) < 0
            || pt_size_product(elements, sizeof(double), &task->bytes) < 0) goto failed;
        if (is_callback(node)) task->pinned = 1;
        for (Py_ssize_t j = 0; j < task->dependency_count; ++j)
            if (task->dependencies[j].active) {
                PtTask *input = &graph->tasks[task->dependencies[j].task];
                if (i > input->last_use) input->last_use = i;
            }
    }
    for (Py_ssize_t i = graph->schedule_count; i-- > 0;) {
        PtTask *task = &graph->tasks[graph->schedule[i]];
        if (!task->pinned) continue;
        for (Py_ssize_t j = 0; j < task->dependency_count; ++j)
            if (task->dependencies[j].active)
                graph->tasks[task->dependencies[j].task].pinned = 1;
    }
    for (Py_ssize_t i = 0; i < root_count; ++i) {
        Py_ssize_t index = graph->roots[i], slot = graph->root_slots[i];
        PtTask *task = &graph->tasks[index];
        task->last_use = graph->schedule_count;
        if (first_roots[index] < 0) first_roots[index] = i - slot;
        if (first_roots[index] < 0 || first_roots[index] + slot != i)
            contiguous[index] = 0;
        ++root_counts[index];
    }
    if (source_requests(graph) < 0) goto failed;
    Py_ssize_t arena_bytes = 0, free_count = 0, workspace_bytes = 0;
    for (Py_ssize_t i = 0; i < graph->schedule_count; ++i) {
        Py_ssize_t index = graph->schedule[i];
        PtTask *task = &graph->tasks[index];
        PtGraphNode *node = &graph->nodes[task->node];
        Py_ssize_t task_rows = (Py_ssize_t)(task->range.stop - task->range.start);
        task->direct = !task->pinned && contiguous[index] && first_roots[index] >= 0
            && root_counts[index] == node->column_count && !is_callback(node);
        if (task->direct) task->offset = first_roots[index] * rows * (Py_ssize_t)sizeof(double);
        if (!task->direct && !task->pinned) {
            if (node->kind == PN_SAVED && node->source_type == 'F' && host_little_endian()
                && task->range.periodicity == node->source_range.periodicity
                && task->range.start >= node->source_range.start
                && task->range.stop <= node->source_range.stop && task_rows)
                task->borrowed = 1;
            else if (node->kind == PN_PANDAS
                && task->range.periodicity == node->source_range.periodicity
                && task->range.start == node->source_range.start
                && task->range.stop == node->source_range.stop)
                task->borrowed = 2;
        }
        Py_ssize_t input_rows = task_rows;
        for (Py_ssize_t j = 0; j < task->dependency_count; ++j) {
            PtDependency dependency = task->dependencies[j];
            if (dependency.active) {
                Py_ssize_t length = (Py_ssize_t)(dependency.range.stop - dependency.range.start);
                if (length > input_rows) input_rows = length;
            }
        }
        if (node->kind == PN_SAVED) {
            Py_ssize_t source_rows = (Py_ssize_t)(task->source_range.stop - task->source_range.start);
            if (source_rows > input_rows) input_rows = source_rows;
        }
        size_t workspace = pt_workspace_size(input_rows,
            task->dependency_count > node->column_count ? task->dependency_count : node->column_count);
        size_t extra = (size_t)input_rows * sizeof(ptrdiff_t)
            + (size_t)(task->dependency_count + 1) * sizeof(PtColumn) + 256;
        if (workspace == SIZE_MAX || extra > (size_t)PY_SSIZE_T_MAX
            || workspace > (size_t)PY_SSIZE_T_MAX - extra) {
            PyErr_SetString(PyExc_OverflowError, "Native graph workspace overflow");
            goto failed;
        }
        workspace += extra;
        if ((Py_ssize_t)workspace > workspace_bytes) workspace_bytes = (Py_ssize_t)workspace;
        for (Py_ssize_t expired = expirations[i]; expired >= 0; expired = next_expiry[expired]) {
            PtTask *previous = &graph->tasks[expired];
            Py_ssize_t size;
            if (aligned_size(previous->bytes, &size) < 0) goto failed;
            Py_ssize_t offset = previous->offset;
            for (Py_ssize_t j = 0; j < free_count;) {
                if (free_blocks[j].offset + free_blocks[j].size == offset) {
                    offset = free_blocks[j].offset; size += free_blocks[j].size;
                } else if (offset + size == free_blocks[j].offset) size += free_blocks[j].size;
                else { ++j; continue; }
                free_blocks[j] = free_blocks[--free_count];
                j = 0;
            }
            free_blocks[free_count++] = (FreeBlock){offset, size};
        }
        if (!task->direct && !task->borrowed && !task->pinned) {
            Py_ssize_t size;
            if (aligned_size(task->bytes, &size) < 0) goto failed;
            Py_ssize_t best = -1;
            for (Py_ssize_t j = 0; j < free_count; ++j)
                if (free_blocks[j].size >= size
                    && (best < 0 || free_blocks[j].size < free_blocks[best].size)) best = j;
            if (best >= 0) {
                task->offset = free_blocks[best].offset;
                free_blocks[best].offset += size; free_blocks[best].size -= size;
                if (!free_blocks[best].size) free_blocks[best] = free_blocks[--free_count];
            } else {
                if (arena_bytes > PY_SSIZE_T_MAX - size) {
                    PyErr_SetString(PyExc_OverflowError, "Native scratch arena overflow");
                    goto failed;
                }
                task->offset = arena_bytes; arena_bytes += size;
            }
            Py_ssize_t expiry = task->last_use + 1;
            next_expiry[index] = expirations[expiry];
            expirations[expiry] = index;
        }
    }
    if (aligned_size(workspace_bytes, &graph->workspace_bytes) < 0
        || arena_bytes > PY_SSIZE_T_MAX - graph->workspace_bytes) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_OverflowError, "Native workspace overflow");
        goto failed;
    }
    graph->scratch_bytes = arena_bytes + graph->workspace_bytes;
    graph->scratch_owner = pt_buffer_new(graph->scratch_bytes);
    graph->result_owner = pt_buffer_new(graph->result_bytes);
    if (!graph->scratch_owner || !graph->result_owner) goto failed;
    graph->workspace = ((PtBuffer *)graph->scratch_owner)->data + arena_bytes;
    for (Py_ssize_t i = 0; i < graph->schedule_count; ++i) {
        PtTask *task = &graph->tasks[graph->schedule[i]];
        PtGraphNode *node = &graph->nodes[task->node];
        Py_ssize_t task_rows = (Py_ssize_t)(task->range.stop - task->range.start);
        task->output = (PtArray){NULL, task_rows, node->column_count, sizeof(double),
                                 task_rows * (Py_ssize_t)sizeof(double)};
        if (task->borrowed) {
            if (task->borrowed == 2) {
                task->output = node->pandas;
                task->owner = Py_NewRef(node->pandas_owner);
                graph->borrowed_bytes += task->bytes;
            }
            continue;
        }
        if (task->direct) task->owner = Py_NewRef(graph->result_owner);
        else if (task->pinned) {
            task->owner = pt_buffer_new(task->bytes);
            graph->callback_bytes += task->bytes;
        } else task->owner = Py_NewRef(graph->scratch_owner);
        if (!task->owner) goto failed;
        task->output.data = (char *)((PtBuffer *)task->owner)->data
            + (task->pinned ? 0 : task->offset);
    }
    PyMem_Free(first_roots); PyMem_Free(root_counts); PyMem_Free(contiguous);
    PyMem_Free(free_blocks); PyMem_Free(expirations); PyMem_Free(next_expiry);
    return 0;
failed:
    PyMem_Free(first_roots); PyMem_Free(root_counts); PyMem_Free(contiguous);
    PyMem_Free(free_blocks); PyMem_Free(expirations); PyMem_Free(next_expiry);
    return -1;
}
