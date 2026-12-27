#ifndef PYNTO_GRAPH_H
#define PYNTO_GRAPH_H

#include "core.h"
#include "calendar.h"

typedef enum {
    PN_CALLBACK, PN_GENERATOR, PN_CONSTANT, PN_RANDOM, PN_TIMESTAMP, PN_ORDINAL,
    PN_DAYCOUNT, PN_YEARFRAC, PN_PANDAS, PN_SAVED, PN_KERNEL, PN_ROLLING,
    PN_PERIOD, PN_START, PN_FILLFIRST, PN_FILL, PN_FFILL, PN_JOIN
} PtNodeKind;

typedef struct {
    int valid, periodicity;
    int64_t first, stop;
} PtBounds;

typedef struct {
    PyObject *column;
    Py_ssize_t column_index;
    int resampler;
} PtGraphEdge;

typedef struct {
    PyObject *shared, *column;
    Py_ssize_t node, slot, input_count;
    PtGraphEdge *inputs;
    PtBounds bounds;
    int bounds_state;
} PtGraphColumn;

typedef struct {
    PyObject *group, *column, *metadata, *data_key;
    PyObject *pandas_owner;
    Py_buffer pandas_buffer;
    PtArray pandas;
    PtRange source_range;
    Py_ssize_t *members, column_count;
    PtNodeKind kind, range_kind;
    PtKernel kernel;
    int bounds_kind, source_type, leave_end, periodicity, round, custom_compute;
    int64_t parameter;
    double value;
} PtGraphNode;

typedef struct {
    Py_ssize_t task, slot;
    PyObject *column;
    PtRange range;
    int resampler, active;
} PtDependency;

typedef struct {
    Py_ssize_t node, dependency_count;
    PtDependency *dependencies;
    PtRange range, source_range;
    int resampler, state, prepared, pinned, borrowed, direct, constant_rows;
    Py_ssize_t position, last_use, offset, bytes, request;
    int64_t offset_rows;
    PtArray output;
    PyObject *owner, *array, *range_object, *callback_inputs;
    Py_buffer external_buffer;
} PtTask;

typedef struct {
    PyObject *key, *metadata, *payload;
    Py_buffer buffer;
    PtRange range;
    Py_ssize_t offset, expected;
    int type;
} PtSourceRequest;

typedef struct {
    PyObject_HEAD
    PyObject *stack, *bindings, *column_map, *node_map, *task_map;
    PyObject *scratch_owner, *result_owner, *stats;
    PtGraphColumn *columns;
    PtGraphNode *nodes;
    PtTask *tasks;
    PtSourceRequest *requests;
    Py_ssize_t column_count, column_capacity, node_count, node_capacity;
    Py_ssize_t task_count, task_capacity, request_count, request_capacity;
    Py_ssize_t *schedule, schedule_count, *roots, *root_slots;
    PtRange range;
    Py_ssize_t scratch_bytes, workspace_bytes, result_bytes;
    Py_ssize_t borrowed_bytes, source_copy_bytes, final_copy_bytes, callback_bytes;
    unsigned char *workspace;
    int executed;
} PtGraph;

extern PyTypeObject PtGraphType;

PyObject *pt_graph_binding(PtGraph *graph, const char *name);
int pt_graph_initialize_node(PtGraph *graph, Py_ssize_t index, const char *native_kind);
int pt_graph_range(PyObject *object, PtRange *range);
PyObject *pt_graph_range_object(PtGraph *graph, PtRange range);
int pt_graph_period(PyObject *periodicity);
int64_t pt_graph_integer(PyObject *object, const char *name);
int pt_graph_resampler(PyObject *column);
PyObject *pt_graph_bounds_object(PtGraph *graph, PtBounds bounds);
int pt_graph_specialize(PtGraph *graph, PtRange range);
int pt_graph_allocate(PtGraph *graph);
int pt_graph_execute(PtGraph *graph);
double pt_graph_clock(PtGraph *graph);
int pt_graph_stat_seconds(PtGraph *graph, const char *name, double value);
PyObject *pt_graph_array(PtGraph *graph, PyObject *owner, PtArray array,
                         Py_ssize_t offset);

#endif
