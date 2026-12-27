from __future__ import annotations

import gc
import os
import sqlite3
import subprocess
import sys
import unittest
import uuid
from dataclasses import dataclass, field
from unittest.mock import patch

import numpy as np
import pandas as pd

import pynto as pt
from pynto import _engine, _native, database, words
from pynto._kernels import Kernel
from pynto.base import Column, SavedColumn, Word
from pynto.connection import SQLiteConnection
from pynto.periods import Periodicity, Range


@dataclass(kw_only=True, eq=False)
class CallbackColumn(Column):
    retained: list[np.ndarray] = field(default_factory=list)

    def set_input_range(self, inputs: list[Column]) -> None:
        assert self.range_ is not None
        for column in inputs:
            column.set_range(self.range_.expand(-3))

    def operate(self) -> None:
        self.retained.extend((self.inputs[0].values, self.values))
        self.values[:] = self.input_values[3:] * 2


class CallbackWord(Word):
    def __init__(self, retained: list[np.ndarray]):
        super().__init__('neg', pt.vocabulary.vocab)
        self.retained = retained

    def operate(self, stack: list[Column]) -> None:
        source = stack.pop()
        column = CallbackColumn(header=source.header, retained=self.retained)
        column.shared.open_inputs.append(source)
        stack.append(column)


class SuppliedColumns(Word):
    def __init__(self, columns: list[Column]):
        super().__init__('supplied', pt.vocabulary.vocab)
        self.supplied = columns

    def operate(self, stack: list[Column]) -> None:
        stack.extend(self.supplied)


@dataclass(kw_only=True, eq=False)
class ComputeColumn(Column):
    calls: list[str] = field(default_factory=list)

    def compute(self) -> None:
        self.calls.append('compute')
        super().compute()
        self.group.outputs[(self.range_, self.resampler)] = np.full(
            (len(self.range_), len(self.group.members)), 12.0, order='C'
        )


class TestNativeGraph(unittest.TestCase):
    def test_nested_constant_maps(self):
        word = (
            pt.r4 + ~pt.add.cols[:] + pt.call.copy
            + ~pt.div + pt.partial + pt.map.copy
            + ~pt.div + pt.partial + pt.map
        )
        expected = np.tile([0, 2, 4, 6, 0, 1 / 3, 2 / 3], (17, 1))
        np.testing.assert_array_equal(word.values[0:17], expected)

    def test_constant_arithmetic_stops_at_varying_input(self):
        frame = pd.DataFrame({'x': [3., 5., np.nan]}, index=Periodicity.B[:3].to_index())
        constant = pt.c(7, 3) + pt.sub + 2 + pt.mul
        word = pt.from_pandas(frame) + constant.local + pt.add + 2 + pt.div
        np.testing.assert_array_equal(word.values[:], (frame.to_numpy() + 8) / 2)

    def test_deep_graph_uses_flat_schedule_and_reuses_scratch(self):
        depth = sys.getrecursionlimit() + 101
        evaluator = (pt.c(1) + ~pt.neg + pt.repeat(depth)).values
        actual = evaluator[Range(0, 20, Periodicity.B)]
        np.testing.assert_array_equal(actual, (-1.0) ** depth)
        self.assertEqual(evaluator.stats['tasks'], depth + 1)
        self.assertEqual(evaluator.stats['final_copy_bytes'], 0)
        self.assertLessEqual(
            evaluator.stats['scratch_bytes'] - evaluator.stats['workspace_bytes'], 384
        )

    def test_builtin_evaluation_does_not_concatenate_inputs_or_outputs(self):
        word = pt.c(1, 2, 3) + pt.cadd.cols[:] + pt.ravg(3).cols[:]
        with patch.object(np, 'concatenate', side_effect=AssertionError('copied')):
            result = word.values[Range(0, 16, Periodicity.B)]
        self.assertEqual(result.shape, (16, 3))
        self.assertTrue(result.flags.f_contiguous)
        self.assertTrue(result.flags.writeable)
        result[0, 0] = 77
        self.assertEqual(result[0, 0], 77)

    def test_callback_range_hook_and_escaped_views_have_independent_owners(self):
        retained: list[np.ndarray] = []
        word = pt.period_ordinal + CallbackWord(retained) + pt.inc
        result = word.values[Range(10, 20, Periodicity.B)]
        np.testing.assert_array_equal(result[:, 0], np.arange(10, 20) * 2 + 1)
        self.assertEqual(len(retained), 2)
        gc.collect()
        np.testing.assert_array_equal(retained[0][:, 0], np.arange(7, 20))
        np.testing.assert_array_equal(retained[1][:, 0], np.arange(10, 20) * 2)
        retained[0][:] = -999
        retained[1][:] = -999
        np.testing.assert_array_equal(result[:, 0], np.arange(10, 20) * 2 + 1)

    def test_replaced_builtin_callable_uses_python_bridge(self):
        operation = pt.neg

        def custom(data, *, out):
            out[:] = data + 7

        operation.operation = custom
        result = (pt.c(3) + operation).values[Range(0, 4, Periodicity.B)]
        np.testing.assert_array_equal(result, 10)

    def test_reentrant_callback_does_not_reset_column_identity(self):
        operation = pt.neg

        def custom(data, *, out):
            offset = (pt.c(5) + pt.inc).values[0][0, 0]
            out[:] = data + offset

        operation.operation = custom
        result = (pt.c(3) + operation + pt.dup + pt.add).values[0]
        np.testing.assert_array_equal(result, [[18]])

    def test_grouped_and_mapped_complete_case_scans_are_distinct(self):
        frame = pd.DataFrame(
            [[1, 10], [2, np.nan], [3, 30], [np.nan, 40], [5, 50]],
            index=Periodicity.B[:5].to_index(),
        )
        grouped = (pt.from_pandas(frame) + pt.cadd.cols[:]).values[:]
        mapped = (pt.from_pandas(frame) + ~pt.cadd + pt.map).values[:]
        np.testing.assert_allclose(
            grouped, [[1, 10], [np.nan, np.nan], [4, 40], [np.nan, np.nan], [9, 90]]
        )
        np.testing.assert_allclose(
            mapped, [[1, 10], [3, np.nan], [6, 40], [np.nan, 80], [11, 130]]
        )

    def test_results_do_not_alias_other_evaluations_or_source_frame(self):
        frame = pd.DataFrame(
            np.arange(20, dtype=float).reshape((10, 2)),
            index=Periodicity.B[:10].to_index(),
        )
        word = pt.from_pandas(frame) + pt.inc.cols[:]
        first = word.values[:]
        second = word.values[:]
        self.assertFalse(np.shares_memory(first, second))
        self.assertFalse(np.shares_memory(first, frame.to_numpy()))
        first[:] = -1
        np.testing.assert_array_equal(second, frame.to_numpy() + 1)

    def test_dataframe_shares_and_retains_native_result_storage(self):
        views = []

        def capture(owner, rows, columns, offset):
            view = _engine.array_view(owner, rows, columns, offset)
            views.append(view)
            return view

        with patch.dict(_engine._bindings, array_view=capture):
            frame = (pt.period_ordinal + pt.dup + pt.inc).rows[
                Range(3, 8, Periodicity.B)
            ]
        result = views[-1]
        self.assertTrue(np.shares_memory(frame.to_numpy(copy=False), result))
        result[0, 0] = 100
        self.assertEqual(frame.iat[0, 0], 100)
        frame.iat[0, 1] = 200
        self.assertEqual(result[0, 1], 200)
        views.clear()
        del result
        gc.collect()
        np.testing.assert_array_equal(
            frame.to_numpy(), [[100, 200], [4, 5], [5, 6], [6, 7], [7, 8]]
        )

    def test_nearly_constant_rolling_correlation_matches_bottleneck(self):
        try:
            import bottleneck as bn
        except ImportError:
            self.skipTest('optional Bottleneck compatibility oracle')

        random = np.random.default_rng(42)
        data = np.array([0.1, 0.2]) + random.normal(0, 1e-7, (1024, 2))
        window = 60
        means = bn.move_mean(data, window, axis=0)
        products = bn.move_mean(np.multiply.reduce(data, axis=1), window)
        covariance = (
            (products - np.multiply.reduce(means, axis=1)) * window / (window - 1)
        )
        denominator = np.sqrt(
            np.multiply.reduce(bn.move_var(data, window, axis=0, ddof=1), axis=1)
        )
        expected = np.divide(
            covariance,
            denominator,
            out=np.full_like(covariance, np.nan),
            where=denominator > 0,
        )
        frame = pd.DataFrame(data, index=Periodicity.B[: data.shape[0]].to_index())
        actual = (pt.from_pandas(frame) + pt.rcor(window)).values[:]
        np.testing.assert_allclose(actual[:, 0], expected, rtol=1e-10, atol=1e-10)

    def test_callback_exception_keeps_original_cause(self):
        operation = pt.neg

        def custom(data, *, out):
            raise RuntimeError('custom operation failed')

        operation.operation = custom
        with self.assertRaises(ValueError) as error:
            (pt.c(1) + operation).values[0]
        self.assertIsInstance(error.exception.__cause__, RuntimeError)
        self.assertEqual(str(error.exception.__cause__), 'custom operation failed')

    def test_native_buffer_rejects_negative_and_overflowing_sizes(self):
        for size in (-1, sys.maxsize, sys.maxsize + 1):
            with self.subTest(size=size), self.assertRaises(OverflowError):
                _native.buffer(size)

    def test_native_kernel_rejects_invalid_buffer_and_output_shapes(self):
        with self.assertRaises(TypeError):
            _native.apply('neg', 0, np.zeros(2, dtype=np.int64), np.zeros(2))
        with self.assertRaises(ValueError):
            _native.apply('neg', 0, np.zeros(2), np.zeros(3))
        destination = np.zeros(2)
        destination.flags.writeable = False
        with self.assertRaises(ValueError):
            _native.apply('neg', 0, np.zeros(2), destination)

    def test_custom_compute_override_can_replace_output_storage(self):
        calls: list[str] = []
        column = ComputeColumn(calls=calls)
        result = (SuppliedColumns([column]) + pt.inc).values[Range(0, 4, Periodicity.B)]
        self.assertEqual(calls, ['compute'])
        np.testing.assert_array_equal(result, 13)

    def test_strided_callback_output_retains_its_exporter(self):
        column = Column()
        retained = []

        def compute():
            values = np.arange(16.0).reshape(8, 2)[::-2, :1]
            retained.append(values)
            column.group.outputs[(column.range_, column.resampler)] = values

        column.compute = compute
        result = (SuppliedColumns([column]) + pt.inc).values[Range(0, 4, Periodicity.B)]
        gc.collect()
        np.testing.assert_array_equal(result[:, 0], [15, 11, 7, 3])
        retained[0][:] = -1
        np.testing.assert_array_equal(result[:, 0], [15, 11, 7, 3])

    def test_custom_compute_rejects_an_incompatible_shape(self):
        column = Column()
        column.compute = lambda: column.group.outputs.__setitem__(
            (column.range_, column.resampler), np.zeros((3, 1))
        )
        with self.assertRaises(ValueError) as error:
            SuppliedColumns([column]).values[Range(0, 4, Periodicity.B)]
        self.assertIn('incompatible output shape', str(error.exception.__cause__))

    def test_callback_can_retain_values_from_transitive_inputs(self):
        column = Column()
        column.shared.open_inputs.extend((pt.period_ordinal + pt.inc).stack)
        retained = []

        def operate():
            ancestor = column.inputs[0].inputs[0].values
            retained.append(ancestor)
            column.values[:] = ancestor * 3

        column.operate = operate
        result = (SuppliedColumns([column]) + pt.inc).values[Range(5, 9, Periodicity.B)]
        gc.collect()
        np.testing.assert_array_equal(retained[0][:, 0], np.arange(5, 9))
        np.testing.assert_array_equal(result[:, 0], np.arange(5, 9) * 3 + 1)
        retained[0][:] = -1
        np.testing.assert_array_equal(result[:, 0], np.arange(5, 9) * 3 + 1)

    def test_replaced_builtin_column_methods_use_the_bridge(self):
        column = pt.c(1).stack[0]
        column.operate = lambda: column.values.fill(8)
        np.testing.assert_array_equal(SuppliedColumns([column]).values[0], [[8]])
        column = pt.c(1).stack[0]
        column.generator = lambda range_, values: values.fill(9)
        np.testing.assert_array_equal(SuppliedColumns([column]).values[0], [[9]])

    def test_replaced_builtin_range_hook_uses_the_bridge(self):
        column = (pt.period_ordinal + pt.ravg(3)).stack[0]
        original = column.set_input_range
        calls = []

        def hook(inputs):
            calls.append(True)
            original(inputs)

        column.set_input_range = hook
        result = SuppliedColumns([column]).values[Range(10, 20, Periodicity.B)]
        np.testing.assert_array_equal(result[:, 0], np.arange(9, 19))
        self.assertEqual(calls, [True])

    def test_custom_range_hook_can_extend_and_reorder_the_graph(self):
        @dataclass(kw_only=True, eq=False)
        class EditingColumn(Column):
            def set_input_range(self, inputs):
                inputs.reverse()
                inputs.extend(pt.c(10).stack)
                for offset, input_ in enumerate(inputs):
                    input_.set_range(self.range_.expand(-offset))

            def operate(self):
                first, second, third = self.inputs
                self.values[:] = first.values - second.values[1:] + third.values[2:]

        column = EditingColumn()
        column.shared.open_inputs.extend((pt.period_ordinal + pt.c(100)).stack)
        result = SuppliedColumns([column]).values[Range(10, 14, Periodicity.B)]
        np.testing.assert_array_equal(result[:, 0], np.arange(100, 96, -1))

    def test_grouped_start_preserves_every_output_column(self):
        result = (pt.c(1, 2) + pt.set_start(2).cols[:]).values[
            Range(0, 5, Periodicity.B)
        ]
        np.testing.assert_array_equal(
            result, [[np.nan, np.nan], [np.nan, np.nan], [1, 2], [1, 2], [1, 2]]
        )

    def test_out_of_range_pandas_padding_initializes_all_columns(self):
        frame = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0]], index=Periodicity.B[3:5].to_index()
        )
        result = pt.from_pandas(frame).values[Range(0, 5, Periodicity.B)]
        np.testing.assert_array_equal(
            result, [[np.nan, np.nan]] * 3 + [[1.0, 2.0], [3.0, 4.0]]
        )

    def test_bottleneck_style_rolling_internals_do_not_raise_numpy_errors(self):
        frame = pd.DataFrame(
            [1.0, np.inf, 2.0, 3.0, 4.0], index=Periodicity.B[:5].to_index()
        )
        with np.errstate(all='raise'):
            result = (pt.from_pandas(frame) + pt.rstd(2)).values[:]
        self.assertTrue(np.all(np.isnan(result)))
        with np.errstate(all='raise'):
            np.testing.assert_array_equal(
                (pt.c(1e308) + pt.cmin).values[Range(0, 4, Periodicity.B)], 1e308
            )
            np.testing.assert_array_equal(
                (pt.c(0, 0) + pt.rcor(3)).values[Range(0, 5, Periodicity.B)], np.nan
            )
            self.assertTrue(np.all(np.isinf((pt.c(1e308, 1e308) + pt.add).values[0])))

    def test_numpy_floating_error_policy_and_callback_are_preserved(self):
        with np.errstate(divide='raise'), self.assertRaises(ValueError) as error:
            (pt.c(0) + pt.inv).values[0]
        self.assertIsInstance(error.exception.__cause__, FloatingPointError)
        events = []
        previous = np.geterrcall()
        np.seterrcall(lambda description, flags: events.append((description, flags)))
        try:
            with np.errstate(divide='call'):
                np.testing.assert_array_equal((pt.c(0) + pt.inv).values[0], np.inf)
        finally:
            np.seterrcall(previous)
        self.assertEqual(events, [('divide by zero', 1)])

    def test_cycle_is_reported_without_recursing(self):
        first, second = Column(header='first'), Column(header='second')
        first.shared.open_inputs.append(second)
        second.shared.open_inputs.append(first)
        with self.assertRaisesRegex(ValueError, 'Cycle'):
            SuppliedColumns([first]).values[0]

    def test_timestamp_units_match_pandas_for_each_periodicity(self):
        for period in Periodicity:
            if period is Periodicity.H:
                continue
            with self.subTest(period=period):
                range_ = Range(-20, 80, period)
                expected = range_.to_index().view('int').astype(np.float64)[:, None]
                np.testing.assert_array_equal(pt.timestamp.values[range_], expected)
                direct = np.empty_like(expected)
                words.Timestamp.generate(range_, direct)
                np.testing.assert_array_equal(direct, expected)

    def test_tied_rank_order_matches_existing_numpy_contract(self):
        data = np.random.default_rng(42).integers(0, 4, size=(5, 40)).astype(float)
        data[1, 2:5] = np.nan
        expected = np.full_like(data, np.nan)
        for row, output in zip(data, expected):
            valid = ~np.isnan(row)
            output[valid] = row[valid].argsort().argsort()
        frame = pd.DataFrame(data, index=Periodicity.B[:5].to_index())
        np.testing.assert_array_equal(
            (pt.from_pandas(frame) + pt.rank).values[:], expected
        )

    def test_replaced_generator_is_not_dispatched_as_a_builtin(self):
        generator = pt.period_ordinal
        generator.generator = lambda range_, values: values.fill(42)
        np.testing.assert_array_equal(generator.values[0], [[42]])

    def test_replaced_word_operate_method_is_called(self):
        word = pt.id
        word.operate = lambda stack: stack.clear()
        self.assertIsNone((pt.c(1) + word).values[0])

    def test_class_replacements_before_first_evaluation_are_not_native_builtins(self):
        script = """
import pynto as pt
from pynto.words import GroupOperatorColumn, Reverse

def operate(self):
    self.group_values[:] = self.input_values + 40

Reverse.operate = lambda self, stack: None
GroupOperatorColumn.operate = operate
assert (pt.c(1, 2) + pt.neg.cols[:] + pt.rev).values[0].tolist() == [[41.0, 42.0]]
"""
        result = subprocess.run(
            [sys.executable, '-c', script],
            capture_output=True,
            text=True,
            env=os.environ
            | {'PYNTO_DATABASE': 'sqlite', 'PYNTO_SQLITE_PATH': ':memory:'},
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_custom_root_build_stack_override_is_preserved(self):
        calls = []

        class CustomRoot(Word):
            def build_stack(self, stack=None):
                calls.append('build')
                return pt.c(17).build_stack(stack)

        word = CustomRoot('custom-root', pt.vocabulary.vocab)
        np.testing.assert_array_equal(word.values[0], [[17]])
        self.assertEqual(calls, ['build'])


class TestNativeDefaultOperations(unittest.TestCase):
    def test_builtin_super_word_operations_use_native_stack_handlers(self):
        calls = []

        class CustomReverse(words.Reverse):
            def operate(self, stack):
                calls.append('reverse')
                super().operate(stack)

        word = CustomReverse('custom', pt.vocabulary.vocab, slice(0, 2))
        with patch.object(
            _native, 'operate_word', wraps=_native.operate_word
        ) as native:
            actual = (pt.c(1, 2, 3) + word).values[0]
        np.testing.assert_array_equal(actual, [[3, 2, 1]])
        self.assertEqual(calls, ['reverse'])
        self.assertEqual(native.call_count, 1)

    def test_builtin_super_column_operations_do_not_reexecute_inputs(self):
        calls = []

        def generate(range_, values):
            calls.append('generate')
            values[:] = 5

        @dataclass(kw_only=True, eq=False)
        class CustomNeg(words.GroupOperatorColumn):
            def operate(self):
                calls.append('neg')
                super().operate()
                self.group_values[:] += 2

        source = words.GeneratorColumn(header='source', generator=generate)
        column = CustomNeg(header='result', operation=Kernel('neg'))
        column.shared.open_inputs.append(source)
        with patch.object(
            Kernel, '__call__', side_effect=AssertionError('Python kernel wrapper')
        ):
            actual = SuppliedColumns([column]).values[Range(0, 8, Periodicity.B)]
        np.testing.assert_array_equal(actual, np.full((8, 1), -3))
        self.assertEqual(calls, ['generate', 'neg'])

    def test_builtin_pandas_super_operation_initializes_all_group_columns(self):
        @dataclass(kw_only=True, eq=False)
        class CustomPandas(words.PandasColumn):
            def operate(self):
                self.group_values[:] = 123
                super().operate()

        frame = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0]],
            columns=['a', 'b'],
            index=Periodicity.B[1:3].to_index(),
        )
        group = words.GroupShared(allow_drops=False)
        columns = [
            CustomPandas(header, pandas=frame, round_=False, group=group)
            for header in frame.columns
        ]
        actual = SuppliedColumns(columns).values[Range(0, 4, Periodicity.B)]
        np.testing.assert_array_equal(
            actual, [[np.nan, np.nan], [1, 2], [3, 4], [np.nan, np.nan]]
        )

    def test_inherited_combinator_and_header_hooks_remain_overridable(self):
        class CustomCall(words.Call):
            def get_quotations(self):
                return [super().get_quotations()[0] + pt.inc]

        class CustomAlphabet(words.HeaderAlphabetize):
            @staticmethod
            def alphabet_generator():
                yield 'custom-a'
                yield 'custom-b'

        call = CustomCall('custom-call', pt.vocabulary.vocab)
        np.testing.assert_array_equal((~pt.c(2) + call).values[0], [[3]])
        alphabet = CustomAlphabet('custom-alphabet', pt.vocabulary.vocab)
        actual = (pt.c(1, 2) + alphabet).rows[0]
        self.assertEqual(actual.columns.tolist(), ['custom-a', 'custom-b'])
        np.testing.assert_array_equal(actual.to_numpy(), [[1, 2]])

    def test_super_operations_preserve_history_resampling_and_group_shapes(self):
        x = np.arange(90, dtype=float)
        frame = pd.DataFrame(
            {'a': x + np.sin(x), 'b': np.cos(x / 3) + x / 4},
            index=Periodicity.B[:90].to_index(),
        )
        frame.iloc[[2, 5, 7], 0] = np.nan
        source = pt.from_pandas(frame)
        vocab = pt.vocabulary.vocab
        cases = [
            ('start', words.SetStart('start', vocab)(2), Range(4, 10, Periodicity.B)),
            (
                'start-earlier',
                words.SetStart('start', vocab)(-2),
                Range(4, 10, Periodicity.B),
            ),
            (
                'fillfirst',
                words.FillFirst('first', vocab)(3),
                Range(4, 10, Periodicity.B),
            ),
            ('ffill', words.FFill('ffill', vocab)(3), Range(4, 10, Periodicity.B)),
            (
                'join',
                words.Join('join', vocab)(Periodicity.B[6][-1]),
                Range(4, 10, Periodicity.B),
            ),
            (
                'join-before',
                words.Join('join', vocab)(Periodicity.B[6][-1]),
                Range(0, 4, Periodicity.B),
            ),
            (
                'join-after',
                words.Join('join', vocab)(Periodicity.B[6][-1]),
                Range(8, 12, Periodicity.B),
            ),
            (
                'reduction',
                words.Reduction('sum', vocab, Kernel('add', mode=1))(True),
                Range(4, 10, Periodicity.B),
            ),
            (
                'rolling-correlation',
                words.RollingReduction('cor', vocab, Kernel('cor', mode=3))(3),
                Range(4, 10, Periodicity.B),
            ),
            (
                'periodicity',
                words.SetPeriodicity('period', vocab)(Periodicity.B),
                Range(0, 2, Periodicity.M),
            ),
        ]
        for name, operation, range_ in cases:
            with self.subTest(operation=name):
                word = source + operation.cols[:]
                expected = word.values[range_]
                stack = word.build_stack()
                base = type(stack[0])

                class CustomColumn(base):
                    def operate(self):
                        super().operate()

                for column in stack:
                    column.__class__ = CustomColumn
                actual = SuppliedColumns(stack).values[range_]
                np.testing.assert_array_equal(actual, expected)

    def test_kernel_subclass_callables_are_not_treated_as_native_descriptors(self):
        class CustomKernel(Kernel):
            def __call__(self, data, *, out):
                out[:] = data + 10

        operation = words.GroupOperator(
            'custom-kernel', pt.vocabulary.vocab, CustomKernel('neg'), slice(None)
        )
        np.testing.assert_array_equal((pt.c(1, 2) + operation).values[0], [[11, 12]])

    def test_super_operation_rejects_short_inputs_before_writing_output(self):
        @dataclass(kw_only=True, eq=False)
        class ShortInput(words.GroupOperatorColumn):
            @property
            def input_values(self):
                return super().input_values[:-1]

        source = words.GeneratorColumn(
            header='source', generator=lambda range_, values: values.fill(5)
        )
        column = ShortInput(header='result', operation=Kernel('neg'))
        column.shared.open_inputs.append(source)
        with self.assertRaises(ValueError) as error:
            SuppliedColumns([column]).values[Range(0, 8, Periodicity.B)]
        self.assertIn('input and output lengths', str(error.exception.__cause__))

    def test_repeat_quotation_override_runs_once_per_iteration(self):
        calls = []

        class CustomRepeat(words.Repeat):
            def get_quotations(self):
                calls.append(len(calls) + 1)
                return [pt.c(calls[-1])]

        repeat = CustomRepeat('custom-repeat', pt.vocabulary.vocab)(3)
        np.testing.assert_array_equal(repeat.values[0], [[1, 2, 3]])
        self.assertEqual(calls, [1, 2, 3])
        repeat = CustomRepeat('custom-repeat', pt.vocabulary.vocab)(0)
        self.assertIsNone(repeat.values[0])
        self.assertEqual(calls, [1, 2, 3])

    def test_quoted_custom_build_stack_override_can_call_super(self):
        calls = []

        class CustomBuild(Word):
            def build_stack(self, stack=None):
                calls.append('build')
                stack = super().build_stack(stack)
                stack.append(
                    words.GeneratorColumn(
                        header='custom', generator=lambda range_, values: values.fill(7)
                    )
                )
                return stack

        class CustomCall(words.Call):
            def operate(self, stack):
                super().operate(stack)

        for call_type in (words.Call, CustomCall):
            with self.subTest(call_type=call_type):
                source = CustomBuild('custom-source', pt.vocabulary.vocab, slice(-1, 0))
                call = call_type('call', pt.vocabulary.vocab)
                np.testing.assert_array_equal((~source + call).values[0], [[7]])
        self.assertEqual(calls, ['build', 'build'])

    def test_conditional_quotation_hooks_run_after_the_predicate(self):
        calls = []

        class CustomIf(words.IfHeaders):
            def get_quotations(self):
                calls.append('quotation')
                return [pt.c(7)]

        for apply in (False, True):
            calls.clear()

            def predicate(headers):
                calls.append('predicate')
                return apply

            word = CustomIf('custom-if', pt.vocabulary.vocab)(predicate)
            np.testing.assert_array_equal(
                (pt.c(1) + word).values[0], [[1, 7]] if apply else [[1]]
            )
            self.assertEqual(
                calls, ['predicate', 'quotation'] if apply else ['predicate']
            )


class TestNativeDatabase(unittest.TestCase):
    def setUp(self):
        self.connection = SQLiteConnection(':memory:')
        self.client = database.Db(connection=self.connection)
        client_patch = patch.object(database, '_CLIENT', self.client)
        client_patch.start()
        self.addCleanup(self.connection.close)
        self.addCleanup(client_patch.stop)

    def test_metadata_cache_batches_misses_and_expires_on_exception(self):
        frame = pd.DataFrame({'a': [1., 2.]}, index=Periodicity.B[:2].to_index())
        self.client['first'] = frame
        self.client['second'] = frame * 2
        with patch.object(
            database, '_native_metadata_query', wraps=database._native_metadata_query
        ) as query:
            with self.assertRaisesRegex(RuntimeError, 'done'), pt.metadata_cache():
                self.assertEqual(pt.load('first').columns, ['a'])
                result = self.client.get_metadata_many(['second', 'first', 'second'])
                self.assertEqual([r[0].key for r in result], ['second', 'first', 'second'])
                self.assertEqual(query.call_args.args[1], ['second'])
                result[0].clear()
                self.assertEqual(pt.load('second').columns, ['a'])
                pd.testing.assert_frame_equal(pt.load('first').all, frame)
                self.assertEqual(query.call_count, 2)
                raise RuntimeError('done')
            self.client.get_metadata('first')
            self.assertEqual(query.call_count, 3)

    def test_metadata_cache_respects_writes_and_missing_keys(self):
        frame = pd.DataFrame({'a': [1., 2.]}, index=Periodicity.B[:2].to_index())
        self.client['frame'] = frame
        with pt.metadata_cache():
            word = pt.load('frame')
            self.assertEqual(word.columns, ['a'])
            with pt.metadata_cache():
                self.client['frame', True] = frame.rename(columns={'a': 'b'})
            self.assertEqual(word.columns, ['b'])
            del self.client['frame']
            with self.assertRaises(KeyError):
                word.build_stack()
            with self.assertRaises(KeyError):
                self.client.get_metadata('frame')

    def test_early_keep_preserves_headers_selection_and_cached_metadata(self):
        frame = pd.DataFrame(
            [[1., 2., 3.], [4., 5., 6.]],
            columns=['aa', 'b', 'ab'], index=Periodicity.B[:2].to_index()
        )
        self.client['frame'] = frame
        with pt.metadata_cache():
            word = pt.load('frame') + pt.keep.cols['^a.']
            self.assertEqual(
                len(_engine.prefetch_saved(self.client, word.prev)['frame']), 2
            )
            pd.testing.assert_frame_equal(word.all, frame[['aa', 'ab']])
            self.assertEqual(pt.load('frame').columns, ['aa', 'b', 'ab'])
            self.assertEqual((pt.load('frame') + pt.keep.cols['missing']).columns, [])
            self.assertEqual(
                (pt.load('frame') + pt.keep.cols[['b', 'a', 'b']]).columns,
                ['b', 'aa', 'ab', 'b'],
            )
            self.assertEqual((pt.c(1) + pt.hset('ax') + word).columns, ['ax', 'aa', 'ab'])
            self.assertEqual(
                (pt.load('frame') + pt.load('frame') + pt.keep.cols['aa']).columns,
                ['aa', 'aa'],
            )

    def test_early_keep_matches_composite_headers(self):
        dates = Periodicity.B[:2].to_index()
        frame = pd.DataFrame(
            {'cost': [1., 2., 3., 4.], 'price': [5., 6., 7., 8.]},
            index=pd.MultiIndex.from_product([dates, ['A', 'B']]),
        )
        self.client['portfolio'] = frame
        word = pt.load('portfolio') + pt.keep.cols[r'price\$B$']
        self.assertEqual(word.columns, ['price$B'])
        np.testing.assert_array_equal(word.values[:], [[6.], [8.]])

    def test_compiled_rows_reuse_stack_but_read_current_values(self):
        frame = pd.DataFrame({'a': [1., 2., 3.]}, index=Periodicity.B[:3].to_index())
        self.client['series'] = frame
        word = pt.load('series') + pt.inc
        with patch.object(_engine, 'build_stack', wraps=_engine.build_stack) as build:
            rows = word.rows.compile()
            first = rows[:2]
            self.client['series'] = frame * 10
            second = rows[1:3]
            build.assert_called_once_with(word, None)
        pd.testing.assert_frame_equal(first, frame.iloc[:2] + 1)
        pd.testing.assert_frame_equal(second, frame.iloc[1:] * 10 + 1)
        self.assertEqual(rows.stats['unique_requests'], 1)

    def test_compiled_values_preserve_empty_stacks_and_range_changes(self):
        values = (pt.c(2) + pt.cadd).values.compile()
        np.testing.assert_array_equal(values[0:3], [[2.], [4.], [6.]])
        np.testing.assert_array_equal(values[1:2], [[2.]])
        empty = pt.id.values.compile()
        with patch.object(_engine, 'build_stack', side_effect=AssertionError):
            self.assertIsNone(empty[:])

    def test_float_sources_are_borrowed_and_requests_deduplicated(self):
        data = np.arange(1, 17, dtype=float)
        frame = pd.DataFrame({'a': data}, index=Periodicity.B[:16].to_index())
        self.client['native'] = frame
        evaluator = (pt.load('native#a') + pt.load('native#a') + pt.add).values
        result = evaluator[:]
        np.testing.assert_array_equal(result[:, 0], data * 2)
        self.assertEqual(evaluator.stats['unique_requests'], 1)
        self.assertEqual(evaluator.stats['native_storage_requests'], 1)
        self.assertEqual(evaluator.stats['source_copy_bytes'], 0)
        self.assertEqual(evaluator.stats['final_copy_bytes'], 0)
        self.assertGreaterEqual(evaluator.stats['borrowed_bytes'], data.nbytes)
        result[:] = -1
        np.testing.assert_array_equal(self.client['native'].to_numpy()[:, 0], data)

    def test_native_reads_preserve_replaced_request_and_batch_methods(self):
        self.client['native'] = pd.DataFrame(
            {'a': [1.0, 2.0]}, index=Periodicity.B[:2].to_index()
        )
        for owner, name in ((self.client, '_req'), (self.connection, 'batch')):
            with (
                self.subTest(method=name),
                patch.object(owner, name, wraps=getattr(owner, name)) as hook,
            ):
                evaluator = pt.load('native').values
                np.testing.assert_array_equal(evaluator[:], [[1.0], [2.0]])
                self.assertEqual(evaluator.stats['native_storage_requests'], 0)
                hook.assert_called()

    def test_consecutive_saved_words_batch_metadata_without_crossing_callbacks(self):
        frame = pd.DataFrame({'a': [1.0, 2.0]}, index=Periodicity.B[:2].to_index())
        self.client['first'] = frame
        self.client['second'] = frame * 2
        self.connection.stats(reset=True)
        result = (pt.load('first') + pt.load('second')).values[:]
        np.testing.assert_array_equal(result, [[1.0, 2.0], [2.0, 4.0]])
        self.assertEqual(self.connection.stats()['batches'], 2)

        client = self.client

        class Rewrite(Word):
            def operate(self, stack: list[Column]) -> None:
                stack.clear()
                client['first', True] = frame * 3

        result = (
            pt.load('first')
            + Rewrite('rewrite', pt.vocabulary.vocab)
            + pt.load('first')
        ).values[:]
        np.testing.assert_array_equal(result, [[3.0], [6.0]])

    def test_prefetch_defers_missing_key_until_its_word_is_executed(self):
        self.client['native'] = pd.DataFrame(
            {'a': [1.0]}, index=Periodicity.B[:1].to_index()
        )
        stack: list[Column] = []
        with self.assertRaisesRegex(KeyError, 'missing'):
            _native.build_stack(
                pt.load('native') + pt.load('missing'), stack, _engine._bindings
            )
        self.assertEqual(len(stack), 1)
        self.assertEqual(stack[0].header, 'a')

    def test_header_callbacks_invalidate_saved_metadata_before_the_next_load(self):
        frame = pd.DataFrame({'a': [1.0, 2.0]}, index=Periodicity.B[:2].to_index())
        self.client['native'] = frame

        def rewrite(header):
            self.client['native', True] = frame * 3
            return header

        result = (
            pt.load('native')
            + pt.happly(rewrite)
            + pt.load('native')
            + pt.keep.cols[-1]
        ).values[:]
        np.testing.assert_array_equal(result, [[3.0], [6.0]])

    def test_native_source_errors_keep_sqlite_exception_categories(self):
        self.client['native'] = pd.DataFrame(
            {'a': [1.0]}, index=Periodicity.B[:1].to_index()
        )
        column = SavedColumn(md=self.client.get_metadata('native')[0])
        self.connection.close()
        with self.assertRaises(sqlite3.ProgrammingError):
            SuppliedColumns([column]).values[:]

    def test_saved_integer_and_boolean_columns_convert_once(self):
        frame = pd.DataFrame(
            {
                'integer': np.array([1, 2**53 + 1, -(2**53) - 1, 4], dtype=np.int64),
                'boolean': [True, False, False, True],
            },
            index=Periodicity.B[:4].to_index(),
        )
        self.client['native'] = frame
        result = pt.load('native').values[:]
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, frame.to_numpy(dtype=np.float64))

    def test_nonoverlapping_single_boolean_source_does_not_read_its_last_byte(self):
        self.client['native'] = pd.DataFrame(
            {'a': [True]}, index=Periodicity.B[:1].to_index()
        )
        evaluator = pt.load('native').values
        np.testing.assert_array_equal(
            evaluator[Range(2, 4, Periodicity.B)], [[np.nan], [np.nan]]
        )
        self.assertEqual(evaluator.stats['unique_requests'], 0)

    def test_truncated_source_is_an_explicit_error(self):
        self.client['native'] = pd.DataFrame(
            {'a': [1.0, 2.0]}, index=Periodicity.B[:2].to_index()
        )
        metadata = self.client.get_metadata('native')[0]
        batch = self.connection.batch()
        batch.delete(metadata.data_key)
        batch.set_range(metadata.data_key, 0, b'\0')
        batch.execute()
        with self.assertRaisesRegex(ValueError, 'Truncated or corrupt'):
            pt.load('native').values[:]

    def test_saved_subclass_compute_hook_is_preserved(self):
        calls: list[str] = []

        @dataclass(kw_only=True, eq=False)
        class CustomSaved(SavedColumn):
            def compute(self):
                calls.append('compute')
                super().compute()

        self.client['native'] = pd.DataFrame(
            {'a': [1.0, 2.0]}, index=Periodicity.B[:2].to_index()
        )
        column = CustomSaved(md=self.client.get_metadata('native')[0])
        result = SuppliedColumns([column]).values[:]
        np.testing.assert_array_equal(result, [[1.0], [2.0]])
        self.assertEqual(calls, ['compute'])

    def test_saved_subclass_cannot_make_native_write_to_a_readonly_buffer(self):
        @dataclass(kw_only=True, eq=False)
        class ReadonlySaved(SavedColumn):
            def compute(self):
                super().compute()
                self.group_values.flags.writeable = False

        self.client['native'] = pd.DataFrame(
            {'a': [1.0, 2.0]}, index=Periodicity.B[:2].to_index()
        )
        column = ReadonlySaved(md=self.client.get_metadata('native')[0])
        with self.assertRaises(ValueError) as error:
            SuppliedColumns([column]).values[:]
        self.assertIsInstance(error.exception.__cause__, ValueError)


@unittest.skipUnless(
    os.environ.get('PYNTO_TEST_REDIS') == '1', 'opt-in live Redis test'
)
class TestNativeLiveRedis(unittest.TestCase):
    def test_namespaced_read_write_and_exact_cleanup(self):
        client = database.Db(**database._redis_kwargs_from_env())
        self.addCleanup(client.connection.close)
        key = f'native-test:{uuid.uuid4().hex}'
        frame = pd.DataFrame(
            {
                'float': np.arange(1, 33, dtype=float),
                'integer': np.arange(1, 33, dtype=np.int64),
                'boolean': [True, *([False] * 30), True],
            },
            index=Periodicity.B[:32].to_index(),
        )
        created = []
        try:
            with patch.object(database, '_CLIENT', client):
                client[key] = frame
                result = (pt.load(key) + pt.inc.cols[:]).values[:]
                np.testing.assert_array_equal(result, frame.to_numpy(dtype=float) + 1)
        finally:
            prefix = client.make_safe(*client.split_key(key))
            members = client.connection.set_members_by_prefix(database.INDEX, prefix)
            batch = client.connection.batch()
            for packed in members:
                metadata = database.Metadata.unpack(packed)
                if metadata.key == key:
                    created.append(metadata.data_key)
                    batch.delete(metadata.data_key)
                    batch.remove_set_members(database.INDEX, packed)
            batch.execute()
        self.assertEqual(len(created), 3)
        self.assertFalse(
            client.connection.set_members_by_prefix(database.INDEX, prefix)
        )
        batch = client.connection.batch()
        for data_key in created:
            batch.get_range(data_key, 0, -1)
        self.assertEqual(batch.execute(), [b''] * len(created))


if __name__ == '__main__':
    unittest.main()
