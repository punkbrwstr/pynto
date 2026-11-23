import unittest
import datetime
import json
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
import pandas as pd
import numpy as np
import pynto as pt
from pynto.base import ResampleMethod, resample
from pynto.connection import SQLiteConnection
from pynto.database import INDEX, DataType, Metadata
from pynto.message_bus import RedisMessageBus


def get_test_data():
    return pd.DataFrame(
        np.arange(12).astype('int64').reshape(3, 4),
        columns=['a', 'b', 'c', 'd'],
        index=pd.date_range('1/1/2019', periods=3, freq='B'),
    )


class TestRedisMessageBus(unittest.TestCase):
    def test_request_uses_short_uuid_response_id(self):
        class PubSub:
            def __init__(self):
                self.channel = None
                self.closed = False

            def subscribe(self, channel):
                self.channel = channel

            def get_message(self):
                return {'data': '{"response": "ok"}'}

            def close(self):
                self.closed = True

        class Connection:
            def __init__(self):
                self.pubsub_ = PubSub()
                self.published = []

            def pubsub(self, **_):
                return self.pubsub_

            def publish(self, channel, payload):
                self.published.append((channel, json.loads(payload)))

        connection = Connection()
        result = RedisMessageBus(connection).request('test', {})

        self.assertEqual(result, 'ok')
        self.assertEqual(connection.published[0][0], 'pynto:req')
        req_id = connection.published[0][1]['id']
        self.assertRegex(req_id, r'^[0-9a-f]{8}$')
        self.assertEqual(connection.pubsub_.channel, f'pynto:res:{req_id}')
        self.assertTrue(connection.pubsub_.closed)


class TestDatabaseSync(unittest.TestCase):
    def _db(self, directory: str, name: str) -> pt.Db:
        return pt.Db(connection=SQLiteConnection(f'{directory}/{name}.sqlite3'))

    @contextmanager
    def _dbs(self) -> Iterator[tuple[pt.Db, pt.Db]]:
        with tempfile.TemporaryDirectory() as directory:
            source = self._db(directory, 'source')
            destination = self._db(directory, 'destination')
            try:
                yield source, destination
            finally:
                source.connection.close()
                destination.connection.close()

    def test_sync_copies_new_frame(self):
        with self._dbs() as (source, destination):
            frame = get_test_data()
            source['sync_new_frame'] = frame

            result = pt.sync_data(source, destination)

            self.assertEqual(result.frames_copied, 1)
            self.assertEqual(result.series_copied, 4)
            pd.testing.assert_frame_equal(destination['sync_new_frame'], frame)

    def test_sync_appends_existing_series(self):
        with self._dbs() as (source, destination):
            frame = pd.DataFrame(
                np.arange(10).astype('int64').reshape(5, 2),
                columns=['a', 'b'],
                index=pd.date_range('1/1/2019', periods=5, freq='B'),
            )
            source['sync_append'] = frame
            destination['sync_append'] = frame.iloc[:3]

            result = pt.sync_data(source, destination)

            self.assertEqual(result.frames_copied, 0)
            self.assertEqual(result.series_appended, 2)
            pd.testing.assert_frame_equal(destination['sync_append'], frame)

    def test_sync_copies_new_series_in_existing_frame(self):
        with self._dbs() as (source, destination):
            frame = pd.DataFrame(
                np.arange(12).astype('int64').reshape(4, 3),
                columns=['a', 'b', 'c'],
                index=pd.date_range('1/1/2019', periods=4, freq='B'),
            )
            source['sync_new_series'] = frame
            destination['sync_new_series'] = frame[['a', 'b']]

            result = pt.sync_data(source, destination)

            self.assertEqual(result.series_copied, 1)
            self.assertEqual(result.series_current, 2)
            pd.testing.assert_frame_equal(destination['sync_new_series'], frame)

    def test_overwrite_assignment_replaces_existing_frame(self):
        with self._dbs() as (database, _):
            initial = pd.DataFrame(
                {'old': [1, 2], 'removed': [3, 4]},
                index=pd.date_range('2019-01-01', periods=2, freq='B'),
            )
            replacement = pd.DataFrame(
                {'new': [5, 6]},
                index=pd.date_range('2020-01-01', periods=2, freq='B'),
            )
            database['replace'] = initial

            database['replace', True] = replacement

            pd.testing.assert_frame_equal(database['replace'], replacement)

    def test_request_excludes_series_starting_at_range_stop(self):
        class Batch:
            def __init__(self):
                self.request = None

            def get_range(self, key, start, stop):
                self.request = (key, start, stop)

        with self._dbs() as (database, _):
            metadata = Metadata(
                10,
                20,
                pt.Periodicity.B,
                DataType.F,
                'test',
                0,
                'value',
                '',
            )
            batch = Batch()

            offset = database._req(metadata, 5, 10, batch)

            self.assertEqual(offset, -1)
            self.assertEqual(batch.request, (metadata.data_key, -1, 0))

    def test_sync_copies_auxiliary_data(self):
        with self._dbs() as (source, destination):
            source.connection.hmset('aux:hash', {'field': 'value'})
            source.connection.zadd('aux:set', {'member': 0.0})

            pt.sync_data(source, destination, auxiliary_prefix='aux:')

            self.assertEqual(
                destination.connection.hgetall('aux:hash'),
                {b'field': b'value'},
            )
            self.assertEqual(destination.connection.set_members('aux:set'), [b'member'])

    def test_deletes_hash_field(self):
        with self._dbs() as (database, _):
            database.connection.hmset('aux:hash', {'removed': 'value', 'kept': 'value'})

            database.connection.hdel('aux:hash', 'removed')

            self.assertEqual(
                database.connection.hgetall('aux:hash'),
                {b'kept': b'value'},
            )

    def test_sync_appends_literal_dollar_column_header(self):
        with self._dbs() as (source, destination):
            source_md = Metadata(
                0,
                5,
                pt.Periodicity.B,
                DataType.N,
                'sync_literal',
                0,
                'price$asset',
                '',
            )
            destination_md = Metadata(
                0,
                3,
                pt.Periodicity.B,
                DataType.N,
                'sync_literal',
                0,
                'price$asset',
                '',
            )
            source_values = np.arange(5).astype('int64')
            destination_values = np.arange(3).astype('int64')
            source_batch = source.connection.batch()
            source_batch.set_range(source_md.data_key, 0, source_values.tobytes())
            source_batch.add_set_members(INDEX, [source_md.pack()])
            source_batch.execute()
            destination_batch = destination.connection.batch()
            destination_batch.set_range(
                destination_md.data_key, 0, destination_values.tobytes()
            )
            destination_batch.add_set_members(INDEX, [destination_md.pack()])
            destination_batch.execute()

            result = pt.sync_data(source, destination)

            self.assertEqual(result.series_appended, 1)
            synced_md = destination.get_metadata('sync_literal')[0]
            synced_values = np.frombuffer(
                destination.connection.get(synced_md.data_key), '<i8'
            )
            self.assertTrue(np.array_equal(synced_values, source_values))


class TestMetadata(unittest.TestCase):
    def test_to_range_discards_metadata_fields(self):
        metadata = Metadata(
            10,
            20,
            pt.Periodicity.B,
            DataType.F,
            'test',
            0,
            'value',
            '',
        )

        result = metadata.to_range()

        self.assertIs(type(result), pt.Range)
        self.assertEqual(result, pt.Range(10, 20, pt.Periodicity.B))


class TestRowIndexing(unittest.TestCase):
    def test_set_periodicity_infers_monthly_rows(self):
        frame = pd.DataFrame(
            {'a': np.arange(12, dtype=float)},
            index=pt.Periodicity.Q['2020-01-01':'2023-01-01'].to_index(),
        )
        word = pt.from_pandas(frame) + pt.set_periodicity('M') + pt.neg
        pd.testing.assert_frame_equal(word.rows[-20:], word.rows[-20::'M'])
        self.assertEqual(len(word.rows[-20:]), 20)
        pd.testing.assert_frame_equal(
            word.rows[-4::'Q'],
            (pt.from_pandas(frame) + pt.neg).rows[-4::'Q'],
        )

    def test_outer_periodicity_override_wins(self):
        frame = pd.DataFrame(
            {'a': np.arange(12, dtype=float)},
            index=pt.Periodicity.Q['2020-01-01':'2023-01-01'].to_index(),
        )
        word = (
            pt.from_pandas(frame)
            + pt.set_periodicity('Q')
            + pt.neg
            + pt.set_periodicity('M')
        )
        pd.testing.assert_frame_equal(word.rows[:], word.rows[::'M'])

    def test_set_start_infers_absolute_start(self):
        frame = get_test_data().iloc[:, :1].astype(float)
        word = pt.from_pandas(frame) + pt.set_start('2019-01-02') + pt.neg
        pd.testing.assert_frame_equal(word.rows[:], -frame.iloc[1:])
        pd.testing.assert_frame_equal(word.rows[:1], -frame.iloc[1:2])
        expected = -frame
        expected.iloc[0] = np.nan
        pd.testing.assert_frame_equal(
            word.rows['2019-01-01':],
            expected,
        )

    def test_set_start_integer_remains_relative(self):
        frame = get_test_data().iloc[:, :1].astype(float)
        word = pt.from_pandas(frame) + pt.set_start(1)
        expected = frame.copy()
        expected.iloc[0] = np.nan
        pd.testing.assert_frame_equal(word.rows[:], expected)

    def test_bounds_union_preserves_independent_branches(self):
        frame = get_test_data().iloc[:, :1].astype(float)
        word = (
            (pt.from_pandas(frame) + pt.set_start('2019-01-02')).local
            + pt.from_pandas(frame).local
            + pt.add
        )
        expected = frame * 2
        expected.iloc[0] = np.nan
        pd.testing.assert_frame_equal(word.rows[:], expected)

    def test_int_index(self):
        with self.subTest('Positive index'):
            self.assertEqual(pt.r5.rows[0].shape[0], 1)
        with self.subTest('Negative index'):
            self.assertEqual(pt.r5.rows[-1].shape[0], 1)
        with self.subTest('Date index'):
            self.assertEqual(pt.r5.rows['2024-05-02'].shape[0], 1)
        with self.subTest('Int range'):
            self.assertEqual(pt.r5.rows[2:5].shape[0], 3)
        with self.subTest('Int range neg'):
            self.assertEqual(pt.r5.rows[-5:-2].shape[0], 3)
        with self.subTest('Int range open start'):
            self.assertEqual(pt.r5.rows[:5].shape[0], 5)
        with self.subTest('Int range open stop'):
            self.assertEqual(pt.r5.rows[-5:].shape[0], 5)
        with self.subTest('Date range'):
            self.assertEqual(pt.r5.rows['2023-04-01':'2023-04-05'].shape[0], 2)
        with self.subTest('Date range pre epoque'):
            self.assertEqual(pt.r5.rows['1969-12-15':'1970-01-08'].shape[0], 18)
        with self.subTest('Date range open'):
            self.assertEqual(pt.r5.rows[:'1970-01-08'].shape[0], 5)
        with self.subTest('Specify per'):
            self.assertEqual(
                pt.r5.rows[:1:'M'].index[0].date(), datetime.date(1970, 1, 30)
            )


class TestColumnIndexing(unittest.TestCase):
    def test_int_index(self):
        a = (pt.r5 + pt.pull.cols[0]).values[0]
        self.assertTrue(np.array_equal(a, np.array([[1.0, 2.0, 3.0, 4.0, 0.0]])))

    def test_int_slice(self):
        a = (pt.r5 + pt.pull.cols[0:2]).values[0]
        self.assertTrue(np.array_equal(a, np.array([[2.0, 3.0, 4.0, 0.0, 1.0]])))

    def test_copy(self):
        a = (pt.r5 + pt.pull.cols[2:4].copy + pt.halpha + pt.neg).rows[0]
        self.assertTrue(
            np.array_equal(a.values, np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 2.0, -3.0]]))
        )
        self.assertEqual(a.columns[-1], 'g')
        self.assertEqual(a.columns[-2], 'f')

    def test_discard(self):
        a = (pt.r5 + pt.pull.cols[2:4].discard).values[0]
        self.assertTrue(np.array_equal(a, np.array([[2.0, 3.0]])))

    def test_discard_original(self):
        a = (pt.c(1) + pt.dup + pt.keep.cols[1]).last
        self.assertEqual(a.values[0], 1.0)

    def test_discard_copy(self):
        a = (pt.c(1) + pt.dup + pt.keep.cols[0]).last
        self.assertEqual(a.values[0], 1.0)

    def test_copy_safety(self):
        a = (pt.r5 + pt.pull.cols[2:4].copy + pt.neg).values[0]
        self.assertEqual(a[0, 3], 3.0)

    def test_header_filter(self):
        a = (pt.r5 + pt.hset('a,b,c,d,e') + pt.pull.cols['d']).values[0]
        self.assertEqual(a[0, -1], 3.0)

    def test_header_filter_duplicate(self):
        a = (pt.r5 + pt.hset('a,d,c,d,e') + pt.pull.cols[['d']].discard).rows[-1]
        self.assertTrue(np.array_equal(a, np.array([[1.0, 3.0]])))

    def test_multiple_header_filter(self):
        a = (pt.r5 + pt.hset('a,b,c,d,e') + pt.pull.cols[['c', 'd']].copy).values[0]
        self.assertTrue(
            np.array_equal(a, np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 2.0, 3.0]]))
        )

    def test_tuple_header_filter(self):
        a = (pt.r5 + pt.hset('a,b,c,d,e') + pt.pull.cols[('c', 'd')].copy).values[0]
        self.assertTrue(
            np.array_equal(a, np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 2.0, 3.0]]))
        )

    def test_multiple_header_with_groups(self):
        a = (
            pt.r4 + pt.inc.cols[:] + pt.halpha + pt.div.cols[['a', 'c']].copy + pt.radd
        ).last.values
        self.assertTrue(np.array_equal(a, np.array([1.0, 2.0, 3.0, 4.0, 2 / 3.0])))

    def test_multiple_header_with_two_groups(self):
        a = (
            pt.r4
            + pt.inc.cols[:]
            + pt.halpha
            + pt.div.cols[['a', 'c']].copy
            + pt.radd.cols[:]
        ).last.values
        self.assertTrue(np.array_equal(a, np.array([2.0, 4.0, 6.0, 8.0, 2 / 3.0])))


class TestOtherColumnIndexingWords(unittest.TestCase):
    def test_drop(self):
        a = (pt.r5 + pt.hset('a,d,c,d,e') + pt.drop.cols['d']).rows[0]
        self.assertTrue(np.array_equal(a, np.array([[0.0, 2.0, 4.0]])))

    def test_keep(self):
        a = (pt.r5 + pt.hset('a,d,c,d,e') + pt.keep.cols['d']).rows[0]
        self.assertTrue(
            np.array_equal(
                a,
                np.array(
                    [
                        [
                            1.0,
                            3,
                        ]
                    ]
                ),
            )
        )

    def test_dup(self):
        a = (pt.r5 + pt.hset('a,d,c,d,e') + pt.dup.cols['d']).rows[0]
        self.assertTrue(
            np.array_equal(a, np.array([[0.0, 1.0, 2.0, 3, 4.0, 1.0, 3.0]]))
        )

    def test_hreplace_default_is_literal(self):
        a = (pt.r2 + pt.hset('Fund|A', 'B') + pt.hreplace(r'^[^|]+\|', '')).columns
        self.assertEqual(a, ['Fund|A', 'B'])

    def test_hreplace_regex(self):
        a = (
            pt.r2 + pt.hset('Fund|A', 'B') + pt.hreplace(r'^[^|]+\|', '', regex=True)
        ).columns
        self.assertEqual(a, ['A', 'B'])

    def test_hreplace_compiled_regex(self):
        a = (
            pt.r2 + pt.hset('Fund|A', 'B') + pt.hreplace(re.compile(r'^[^|]+\|'), '')
        ).columns
        self.assertEqual(a, ['A', 'B'])


class TestOperators(unittest.TestCase):
    def test_binary_add(self):
        a = (pt.r5 + pt.add).values[0]
        self.assertTrue(np.array_equal(a, np.array([[0.0, 1.0, 2.0, 7.0]])))

    def test_cross_add(self):
        a = (pt.r5 + pt.add.cols[:]).values[0]
        self.assertTrue(np.array_equal(a, np.array([[10.0]])))

    def test_rolling_add(self):
        a = (pt.r5 + pt.radd(3)).values[0]
        self.assertTrue(np.array_equal(a, np.array([[0.0, 1.0, 2.0, 3.0, 12.0]])))

    def test_rolling_std(self):
        a = (pt.randn + pt.rstd(50000)).values[0]
        self.assertTrue(abs(a[0] - 1) < 0.01)

    def test_cumulative_std(self):
        a = (pt.randn + pt.cstd).values[:50000]
        self.assertTrue(abs(a[-1] - 1) < 0.01)

    def test_accumulate_add(self):
        a = (pt.r5 + pt.cadd).values[-5:]
        self.assertTrue(np.array_equal(a[-1], np.array([0.0, 1.0, 2.0, 3.0, 20.0])))

    def test_unary(self):
        a = (pt.r5 + pt.neg).values[0]
        self.assertTrue(np.array_equal(a[-1], np.array([0.0, 1.0, 2.0, 3.0, -4.0])))

    def test_unary_multiple(self):
        a = (pt.r5 + pt.neg.cols[:]).values[0]
        self.assertTrue(np.array_equal(a[-1], np.array([-0.0, -1.0, -2.0, -3.0, -4.0])))

    def test_rank(self):
        df = pd.DataFrame(
            np.roll(np.arange(25), 12).reshape((5, 5)),
            index=pt.periods.Periodicity.B[:5].to_index(),
            columns=['a', 'b', 'c', 'd', 'e'],
        )
        a = (pt.from_pandas(df) + pt.rank).values[:]
        self.assertTrue(np.array_equal(a[2], np.array([3.0, 4.0, 0.0, 1.0, 2.0])))
        self.assertTrue(np.array_equal(a[3], np.array([0.0, 1.0, 2.0, 3.0, 4.0])))

    def test_ntile(self):
        result = (pt.r5 + pt.ntile(3)).values[0]

        np.testing.assert_array_equal(result, [[1.0, 1.0, 2.0, 2.0, 3.0]])

    def test_percentile(self):
        result = (pt.r5 + pt.percentile).values[0]

        np.testing.assert_allclose(result, [[0.0, 0.25, 0.5, 0.75, 1.0]])

    def test_cross_sectional_ranking_ignores_nans(self):
        df = pd.DataFrame(
            [[np.nan, 3.0, 1.0, np.nan, 2.0]],
            index=pt.periods.Periodicity.B[:1].to_index(),
            columns=['missing_first', 'three', 'one', 'missing_last', 'two'],
        )
        word = pt.from_pandas(df)

        np.testing.assert_allclose(
            (word + pt.rank).values[0],
            [[np.nan, 2.0, 0.0, np.nan, 1.0]],
            equal_nan=True,
        )
        np.testing.assert_allclose(
            (word + pt.ntile(3)).values[0],
            [[np.nan, 3.0, 1.0, np.nan, 2.0]],
            equal_nan=True,
        )
        np.testing.assert_allclose(
            (word + pt.percentile).values[0],
            [[np.nan, 1.0, 0.0, np.nan, 0.5]],
            equal_nan=True,
        )

    def test_div_last_divides_all_columns_by_final_column(self):
        result = (pt.c(1) + pt.c(2) + pt.c(4) + pt.div_last).values[0]

        np.testing.assert_allclose(result, [[0.25, 0.5]])

    def test_sub_last_subtracts_final_column_and_preserves_headers(self):
        df = pd.DataFrame(
            [[1.0, 2.0, 4.0], [np.nan, 5.0, 2.0], [3.0, 6.0, np.nan]],
            index=pt.periods.Periodicity.B[:3].to_index(),
            columns=['one', 'two', 'last'],
        )

        result = (pt.from_pandas(df) + pt.sub_last).rows[:]

        self.assertEqual(result.columns.tolist(), ['one', 'two'])
        np.testing.assert_allclose(
            result.to_numpy(),
            [[-3.0, -2.0], [np.nan, 3.0], [np.nan, np.nan]],
            equal_nan=True,
        )

    def test_sub_last_requires_two_columns(self):
        with self.assertRaisesRegex(ValueError, 'sub_last requires'):
            (pt.c(1) + pt.sub_last).values[0]

    def test_sub_last_respects_column_selection(self):
        result = (pt.c(10) + pt.c(3) + pt.c(2) + pt.sub_last.cols[1:]).values[0]

        np.testing.assert_allclose(result, [[10.0, 1.0]])

    def test_coalesce_returns_first_non_nan_value_per_row(self):
        df = pd.DataFrame(
            [
                [np.nan, 2.0, 3.0],
                [1.0, 2.0, 3.0],
                [np.nan, np.nan, 3.0],
                [np.nan, np.nan, np.nan],
            ],
            index=pt.periods.Periodicity.B[:4].to_index(),
        )

        result = (pt.from_pandas(df) + pt.coalesce).values[:]

        np.testing.assert_allclose(
            result, [[2.0], [1.0], [3.0], [np.nan]], equal_nan=True
        )


class TestNullary(unittest.TestCase):
    df = pd.DataFrame(
        np.roll(np.arange(25), 12).reshape((5, 5)),
        index=pt.periods.Periodicity.B[:5].to_index(),
        columns=['a', 'b', 'c', 'd', 'e'],
    )

    def test_from_pandas(self):
        a = pt.from_pandas(self.df).values[:]
        self.assertEqual(a.shape[0], 5)
        self.assertEqual(a.shape[1], 5)

    def test_day_count(self):
        a = pt.day_count.values[:5]
        self.assertTrue(np.array_equal(a.T, np.array([[1.0, 1.0, 3.0, 1.0, 1.0]])))


class TestStackManipulation(unittest.TestCase):
    def test_interleave(self):
        a = (pt.r6 + pt.interleave).values[0]
        self.assertTrue(np.array_equal(a, np.array([[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]])))

    def test_id(self):
        a = (pt.r5 + pt.id).values[0]
        self.assertTrue(np.array_equal(a, np.array([[0.0, 1.0, 2.0, 3.0, 4.0]])))

    def test_nip(self):
        # nip keeps only the top column
        a = (pt.r5 + pt.nip).values[0]
        self.assertTrue(np.array_equal(a, np.array([[4.0]])))

    def test_swap(self):
        # swap swaps the top two columns
        a = (pt.r5 + pt.swap).values[0]
        self.assertTrue(np.array_equal(a, np.array([[0.0, 1.0, 2.0, 4.0, 3.0]])))


class TestCombinators(unittest.TestCase):
    def test_map_copy_preserves_every(self):
        result = (pt.id + 2 + 3 + ~pt.mul + pt.map(every=2).copy()).last

        self.assertTrue(
            np.array_equal(result.values, np.array([2.0, 3.0, 6.0]))
        )

    def test_locals_quote(self):
        result = (pt.c(5) + pt.c(6) + ~pt.add + pt.call).rows['2019-01-01'].iloc[0, -1]
        self.assertEqual(result, 11)

    def test_tilde_quote(self):
        result = (pt.c(5) + pt.c(6) + ~pt.add + pt.call).rows['2019-01-01'].iloc[0, -1]
        self.assertEqual(result, 11)

    def test_nested_quotes(self):
        result = (pt.r9 + ~(~(pt.c(100) + pt.sub) + pt.call) + pt.map(every=3)).rows[-1]
        self.assertTrue(
            np.array_equal(result.values[-1], [0, 1.0, -98, 3, 4, -95, 6, 7, -92])
        )

    def test_nested_mix(self):
        result = (pt.r9 + ~(~(pt.c(100) + pt.sub) + pt.call) + pt.map(every=3)).rows[-1]
        self.assertTrue(
            np.array_equal(result.values[-1], [0, 1.0, -98, 3, 4, -95, 6, 7, -92])
        )

    def test_map(self):
        result = (pt.c(5) + pt.c(6) + ~(pt.c(1) + pt.add) + pt.map).rows['2019-01-01']
        self.assertEqual(result.iloc[0, -1], 7)
        self.assertEqual(result.iloc[0, -2], 6)

    def test_hmap(self):
        result = (
            pt.r10
            + pt.hset('c,c,a,b,a,a,b,a,a,b')
            + ~(pt.add.cols[:])
            + pt.hmap
            + pt.hsort
        ).values[-1]
        self.assertTrue(np.array_equal(result[-1], [26.0, 18, 1]))

    def test_ifexists(self):
        expr = (
            pt.r10
            + pt.hset('c,c,a,b,a,a,b,a,a,b')
            + ~(~(pt.c(100) + pt.mul) + pt.ifexists(3) + pt.add.cols[:])
            + pt.hmap
            + pt.hsort
        )
        result = expr.values[-1]
        self.assertTrue(np.array_equal(result[-1], [818.0, 909, 1]))

    def test_ifexistselse(self):
        expr = (
            pt.r10
            + pt.hset('c,c,a,b,a,a,b,a,a,b')
            + ~(
                ~(pt.c(100) + pt.div)
                + ~(pt.c(100) + pt.mul)
                + pt.ifexistselse(3)
                + pt.add.cols[:]
            )
            + pt.hmap
            + pt.hsort
        )
        result = expr.values[-1]
        self.assertTrue(np.array_equal(result[-1], [818.0, 909, 0.01]))

    def test_if(self):
        expr = (
            pt.r10
            + pt.hset('c,c,a,b,a,a,b,a,a,b')
            + ~(
                ~(pt.c(100) + pt.mul)
                + pt.ifheaders(lambda length: len(length) >= 3)
                + pt.add.cols[:]
            )
            + pt.hmap
            + pt.hsort
        )
        result = expr.values[-1]
        self.assertTrue(np.array_equal(result[-1], [818.0, 909, 1]))

    def test_ifelse(self):
        expr = (
            pt.r10
            + pt.hset('c,c,a,b,a,a,b,a,a,b')
            + ~(
                ~(pt.c(100) + pt.div)
                + ~(pt.c(100) + pt.mul)
                + pt.ifheaderselse(lambda length: len(length) >= 3)
                + pt.add.cols[:]
            )
            + pt.hmap
            + pt.hsort
        )
        result = expr.values[-1]
        self.assertTrue(np.array_equal(result[-1], [818.0, 909, 0.01]))

    def test_cleave(self):
        result = (pt.c(4) + ~pt.neg + ~pt.sqrt + pt.cleave).rows[0]
        self.assertEqual(result.iloc[0, -1], 2)
        self.assertEqual(result.iloc[0, -2], -4)

    def test_partial(self):
        result = (pt.r5 + ~pt.mul + pt.partial + pt.map).last.values
        self.assertTrue(np.array_equal(result, [0.0, 4.0, 8.0, 12.0]))

    def test_compose(self):
        result = (
            pt.r5 + ~(pt.c(1) + pt.add) + ~pt.inv + pt.compose + pt.map
        ).last.values
        self.assertTrue(np.array_equal(result, [1, 0.5, 1 / 3, 1 / 4, 1 / 5]))

    def test_repeat(self):
        # Applies ~(c1 + add) three times: 0 + 1 + 1 + 1 = 3
        result = (pt.c(0) + ~(pt.c(1) + pt.add) + pt.repeat(3)).rows[0]
        self.assertEqual(result.iloc[0, -1], 3.0)


class TestHeaders(unittest.TestCase):
    def test_hset(self):
        self.assertEqual((pt.r4 + pt.hset('q', 'w', 'e', 'r')).columns[1], 'w')
        self.assertEqual((pt.r6 + pt.hset('q', 'w', 'e', 'r')).columns[1], 'c1')

    def test_halpha(self):
        self.assertEqual((pt.r10 + pt.halpha).columns[1], 'b')

    def test_hformat(self):
        self.assertEqual(
            (pt.r5 + pt.halpha + ~pt.hformat('{0}x') + pt.map).columns[1], 'bx'
        )

    def test_happly(self):
        self.assertEqual(
            (pt.r5 + pt.halpha + ~pt.happly(lambda h: h.upper()) + pt.map).columns[1],
            'B',
        )

    def test_hindex(self):
        self.assertEqual(
            (pt.r2 + pt.hset('prefix:first', 'prefix:second') + pt.hindex(7, None)).columns,
            ['first', 'second'],
        )

    def test_hsetall(self):
        # hsetall repeats the given headers cyclically
        cols = (pt.r6 + pt.hsetall('x', 'y')).columns
        self.assertEqual(cols[0], 'x')
        self.assertEqual(cols[1], 'y')
        self.assertEqual(cols[2], 'x')
        self.assertEqual(cols[4], 'x')


class TestDataCleanup(unittest.TestCase):
    def test_join(self):
        result = (
            pt.c(1) + pt.nan + pt.join('1970-01-10') + pt.c(3) + pt.join('1970-01-15')
        ).values[6:11]
        self.assertTrue(
            np.array_equal(
                result.T[0], [1.0, np.nan, np.nan, np.nan, 3.0], equal_nan=True
            )
        )

    def test_fill(self):
        result = (
            pt.c(1)
            + pt.nan
            + pt.join('1970-01-10')
            + pt.c(3)
            + pt.join('1970-01-15')
            + pt.fill(2)
        ).values[6:11]
        self.assertTrue(
            np.array_equal(result.T[0], [1.0, 2.0, 2.0, 2.0, 3.0], equal_nan=True)
        )

    def test_ffill(self):
        result = (
            pt.c(1)
            + pt.nan
            + pt.join('1970-01-10')
            + pt.c(3)
            + pt.join('1970-01-15')
            + pt.ffill
        ).values[6:11]
        self.assertTrue(
            np.array_equal(result.T[0], [1.0, 1.0, 1.0, 1.0, 3.0], equal_nan=True)
        )

    def test_ffill_leaveend(self):
        result = (
            pt.c(1)
            + pt.nan
            + pt.join('1970-01-10')
            + pt.c(3)
            + pt.join('1970-01-13')
            + pt.nan
            + pt.join('1970-01-15')
            + pt.ffill(leave_end=True)
        ).values[6:11]
        self.assertTrue(
            np.array_equal(result.T[0], [1.0, 1.0, 3.0, 3.0, np.nan], equal_nan=True)
        )

    def test_ffill_lookback(self):
        df = (
            pt.c(1)
            + pt.nan
            + pt.join('1970-01-10')
            + pt.c(3)
            + pt.join('1970-01-13')
            + pt.nan
            + pt.join('1970-01-15')
            + pt.ffill
        ).rows[6:11]
        result = (pt.from_pandas(df) + pt.ffill(leave_end=False)).values[
            '1970-01-10':'1970-01-16'
        ]
        self.assertTrue(np.array_equal(result.T[0], [1.0, 3.0, 3.0, 3.0]))

    def test_fillfirst(self):
        # fillfirst fills the first row of the evaluated range with the most recent
        # non-NaN value from the lookback window before the range start.
        # rows[7:8] starts at Jan 12 (first B day after Jan 10 join boundary).
        # fillfirst(5) looks back 5 B days and finds Jan 9 = 1.0.
        result = (pt.c(1) + pt.nan + pt.join('1970-01-10') + pt.fillfirst(5)).rows[7:8]
        self.assertEqual(result.iloc[0, 0], 1.0)
        # Without fillfirst, row 7 (Jan 12) is NaN (past the join point)
        result_raw = (pt.c(1) + pt.nan + pt.join('1970-01-10')).rows[7:8]
        self.assertTrue(np.isnan(result_raw.iloc[0, 0]))

    def test_sync(self):
        # sync sets the entire row to NaN when any column has NaN
        result = (pt.c(1) + pt.nan + pt.join('1970-01-10') + pt.c(3) + pt.sync).values[
            6:8
        ]
        # Row 6 (Jan 9): col1=1.0, col2=3.0 — both non-NaN, unchanged
        self.assertEqual(result[0, 0], 1.0)
        self.assertEqual(result[0, 1], 3.0)
        # Row 7 (Jan 12): col1=NaN — entire row becomes NaN
        self.assertTrue(np.isnan(result[1, 0]))
        self.assertTrue(np.isnan(result[1, 1]))

    def test_zero_first(self):
        # zero_first replaces the first (oldest) value with 0, rest unchanged
        result = (pt.c(5) + pt.zero_first).values[:2]
        self.assertEqual(result[0, 0], 0.0)
        self.assertEqual(result[1, 0], 5.0)

    def test_zero_to_na(self):
        # zero_to_na replaces zeros with NaN
        result = (pt.c(0) + pt.zero_to_na).values[0]
        self.assertTrue(np.isnan(result[0, 0]))


class TestUnaryOps(unittest.TestCase):
    def test_lnot(self):
        self.assertTrue(bool((pt.c(0) + pt.lnot).values[0][0, 0]))  # not 0 = True
        self.assertFalse(bool((pt.c(1) + pt.lnot).values[0][0, 0]))  # not 1 = False

    def test_sign(self):
        result = (pt.c(5) + pt.c(-3) + pt.c(0) + pt.sign.cols[:]).values[0]
        self.assertTrue(np.array_equal(result, [[1.0, -1.0, 0.0]]))

    def test_expm1(self):
        # exp(0) - 1 = 0
        result = (pt.c(0) + pt.expm1).values[0]
        self.assertAlmostEqual(result[0, 0], 0.0)

    def test_log1p(self):
        # ln(1 + 0) = 0
        result = (pt.c(0) + pt.log1p).values[0]
        self.assertAlmostEqual(result[0, 0], 0.0)

    def test_inc(self):
        result = (pt.c(5) + pt.inc).values[0]
        self.assertEqual(result[0, 0], 6.0)

    def test_dec(self):
        result = (pt.c(5) + pt.dec).values[0]
        self.assertEqual(result[0, 0], 4.0)


class TestComparisonOps(unittest.TestCase):
    def test_binary_comparisons_return_float_indicators(self):
        cases = [
            ('greater', 3, 2, 1.0),
            ('greater', 2, 3, 0.0),
            ('greater_equal', 3, 3, 1.0),
            ('greater_equal', 2, 3, 0.0),
            ('less', 2, 3, 1.0),
            ('less', 3, 2, 0.0),
            ('less_equal', 3, 3, 1.0),
            ('less_equal', 3, 2, 0.0),
            ('not_equal', 2, 3, 1.0),
            ('not_equal', 3, 3, 0.0),
            ('equal', 3, 3, 1.0),
            ('equal', 2, 3, 0.0),
        ]
        for word, left, right, expected in cases:
            with self.subTest(word=word):
                result = (pt.c(left) + pt.c(right) + getattr(pt, word)).values[0]
                self.assertEqual(result[0, 0], expected)

    def test_comparisons_only_consume_the_last_two_columns(self):
        result = (pt.c(10) + pt.c(3) + pt.c(2) + pt.greater).values[0]

        np.testing.assert_array_equal(result, [[10.0, 1.0]])


class TestNanIgnoring(unittest.TestCase):
    def test_nadd(self):
        # add[:] with any NaN in row → NaN output
        add_result = (pt.c(1) + pt.nan + pt.add.cols[:]).values[0]
        self.assertTrue(np.isnan(add_result[0, 0]))
        # nadd[:] ignores NaN — only outputs NaN when ALL inputs are NaN
        nadd_result = (pt.c(1) + pt.nan + pt.nadd.cols[:]).values[0]
        self.assertEqual(nadd_result[0, 0], 1.0)


class TestReverseCumulative(unittest.TestCase):
    def test_rcadd(self):
        # Reverse cumulative sum of constant 1: each row = number of remaining periods
        result = (pt.c(1) + pt.rcadd).values[-5:]
        self.assertEqual(result[0, 0], 5.0)  # oldest of last 5 has 5 remaining
        self.assertEqual(result[-1, 0], 1.0)  # most recent has only itself


class TestRollingSpecial(unittest.TestCase):
    def test_rzsc_returns_nan_for_zero_variance_windows(self):
        data = self._df().copy()
        data['constant'] = 0.0
        mean = data.rolling(self.WINDOW, min_periods=2).mean()
        std = data.rolling(self.WINDOW, min_periods=2).std(ddof=0)
        expected = ((data - mean) / std.where(std != 0)).iloc[-10:]
        actual = (pt.from_pandas(data) + ~pt.rzsc(self.WINDOW) + pt.map).rows[-10:]
        pd.testing.assert_frame_equal(actual, expected)

    # 20 rows of hardcoded random data (two columns x, y).
    # Expected values were derived by running rolling_cov / rolling_cor / rolling_ewma
    # on the same 7-row window that pynto uses (lookback = max(5, int(5*1.25)) = 6).
    DATA = np.array(
        [
            [0.304717, -1.039984],
            [0.750451, 0.940565],
            [-1.951035, -1.302180],
            [0.127840, -0.316243],
            [-0.016801, -0.853044],
            [0.879398, 0.777792],
            [0.066031, 1.127241],
            [0.467509, -0.859292],
            [0.368751, -0.958883],
            [0.878450, -0.049926],
            [-0.184862, -0.680930],
            [1.222541, -0.154529],
            [-0.428328, -0.352134],
            [0.532309, 0.365444],
            [0.412733, 0.430821],
            [2.141648, -0.406415],
            [-0.512243, -0.813773],
            [0.615979, 1.128972],
            [-0.113947, -0.840156],
            [-0.824481, 0.650593],
        ]
    )
    WINDOW = 5
    # Expected outputs at the last row, computed with rolling_cov/cor/ewma on the
    # 7-row lookback window (rows 13..19):
    COV_EXPECTED = -0.031350114312299955
    COR_EXPECTED = -0.02960627046153315
    EWM_EXPECTED = -0.05362102194787367

    def _df(self, cols=None):
        idx = pt.periods.Periodicity.B[:20].to_index()
        d = self.DATA if cols is None else self.DATA[:, cols]
        c = ['x', 'y'] if cols is None else [['x', 'y'][i] for i in cols]
        return pd.DataFrame(d, columns=c, index=idx)

    def test_rcov(self):
        last = self._df().index[-1]
        result = (pt.from_pandas(self._df()) + pt.rcov(self.WINDOW)).values[last]
        self.assertAlmostEqual(result[0, 0], self.COV_EXPECTED, places=10)

    def test_rcov_multiple_rows(self):
        result = (pt.from_pandas(self._df()) + pt.rcov(self.WINDOW)).rows[-10:]
        expected = (
            self._df()['x']
            .rolling(self.WINDOW)
            .cov(self._df()['y'])
            .iloc[-10:]
        )
        np.testing.assert_allclose(result.iloc[:, 0], expected)

    def test_rcov_with_insufficient_observations(self):
        data = self._df().copy()
        data.iloc[:-6] = np.nan

        result = (pt.from_pandas(data) + pt.rcov(10)).rows[-5:]

        self.assertTrue(result.iloc[:, 0].isna().all())

    def test_rcor(self):
        last = self._df().index[-1]
        result = (pt.from_pandas(self._df()) + pt.rcor(self.WINDOW)).values[last]
        self.assertAlmostEqual(result[0, 0], self.COR_EXPECTED, places=10)

    def test_rcor_multiple_rows(self):
        result = (pt.from_pandas(self._df()) + pt.rcor(self.WINDOW)).rows[-10:]
        expected = self._df()['x'].rolling(self.WINDOW).corr(self._df()['y']).iloc[-10:]
        np.testing.assert_allclose(result.iloc[:, 0], expected)

    def test_ewm_mean(self):
        last = self._df([0]).index[-1]
        result = (pt.from_pandas(self._df([0])) + pt.ewm_mean(self.WINDOW)).values[last]
        self.assertAlmostEqual(result[0, 0], self.EWM_EXPECTED, places=10)


class TestCornerCases(unittest.TestCase):
    def test_siblings_different_ranges(self):
        result = (
            pt.c(1)
            + pt.c(2)
            + pt.neg.cols[:]
            + pt.hset('a,b')
            + pt.radd
            + pt.roll
            + pt.cadd
            + pt.set_start('2025-01-01')
        ).values['2025-05-14']
        self.assertTrue(np.array_equal(result[-1], [-4.0, -96.0], equal_nan=True))

    def test_siblings_no_drop(self):
        result = (
            pt.c(1)
            + pt.c(2)
            + pt.neg.cols[:]
            + pt.hset('a,b')
            + pt.radd
            + pt.roll
            + pt.cadd
            + pt.set_start('2025-01-01')
            + pt.rank
            + pt.drop
        ).values['2025-05-14']
        self.assertEqual(result[0, 0], 1.0)


class TestConstantLiterals(unittest.TestCase):
    def test_int_radd(self):
        # int + Word creates a Constant and chains
        result = (5 + pt.dup + pt.mul).last
        self.assertEqual(result.values[0], 25.0)

    def test_float_add(self):
        # Word + float creates a Constant and chains
        result = (pt.c(3) + 2.5 + pt.add).last
        self.assertEqual(result.values[0], 5.5)

    def test_int_add(self):
        # Word + int creates a Constant and chains
        result = (pt.c(3) + 10 + pt.add).last
        self.assertEqual(result.values[0], 13.0)

    def test_negative_radd(self):
        result = (-5 + pt.neg).last
        self.assertEqual(result.values[0], 5.0)


class TestQuotationSyntax(unittest.TestCase):
    def test_simple_tilde(self):
        # ~word creates a quotation
        result = (pt.c(5) + pt.c(6) + ~pt.add + pt.call).rows['2019-01-01'].iloc[0, -1]
        self.assertEqual(result, 11)

    def test_expression_tilde(self):
        # ~(expr) quotes the expression
        result = (pt.c(5) + pt.c(6) + ~(pt.c(1) + pt.add) + pt.map).rows['2019-01-01']
        self.assertEqual(result.iloc[0, -1], 7)
        self.assertEqual(result.iloc[0, -2], 6)

    def test_nested_tilde(self):
        # Nested quotations
        result = (pt.r9 + ~(~(pt.c(100) + pt.sub) + pt.call) + pt.map(every=3)).rows[-1]
        self.assertTrue(
            np.array_equal(result.values[-1], [0, 1.0, -98, 3, 4, -95, 6, 7, -92])
        )

    def test_double_invert(self):
        # ~~ should unwrap a quotation back to a standard word
        expr = pt.dup + pt.mul
        unquoted = ~~expr
        result = (pt.c(5) + unquoted).last
        self.assertEqual(result.values[0], 25.0)


class DbTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            del pt.db['test']
        except KeyError:
            pass

    @classmethod
    def tearDownClass(cls):
        pass


class FrameTest(DbTest):
    def setUp(self):
        pt.db['test'] = (pt.r10 + pt.halpha).rows[:5]

    def tearDown(self):
        del pt.db['test']

    def test_read_frame(self):
        f = pt.db['test']
        self.assertEqual(f.shape[1], 10)
        self.assertEqual(f.shape[0], 5)
        self.assertEqual(f.sum().sum(), 225)

    def test_read_column(self):
        f = pt.db['test#b']
        self.assertEqual(f.shape[1], 1)
        self.assertEqual(f.shape[0], 5)
        self.assertEqual(f.sum().sum(), 5)

    def test_write_column(self):
        pt.db['test#e'] = pt.c99.rows[:5]
        f = pt.db['test']
        self.assertTrue(
            np.array_equal(
                f.values[-1],
                np.array([0.0, 1.0, 2.0, 3.0, 99.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
            )
        )

    def test_overwrite(self):
        pt.db['test'] = (pt.r10 + pt.rev + pt.halpha).rows[:5]
        f = pt.db['test']
        self.assertEqual(f.values[0, 0], 9.0)

    def test_append_rows(self):
        pt.db['test'] = (pt.r10 + pt.halpha).rows[5:10]
        f = pt.db['test']
        self.assertEqual(f.shape[1], 10)
        self.assertEqual(f.shape[0], 10)

    def test_append_cols(self):
        pt.db['test'] = (pt.r2 + pt.hset('k,l')).rows[5:10]
        f = pt.db['test']
        self.assertEqual(f.shape[1], 12)
        self.assertEqual(f.shape[0], 10)


class IntTest(DbTest):
    def setUp(self):
        pt.db['test'] = (pt.r10 + pt.halpha).rows[:5].astype(np.int64)

    def tearDown(self):
        del pt.db['test']

    def test_read_frame(self):
        f = pt.db['test']
        self.assertEqual(f.shape[1], 10)
        self.assertEqual(f.shape[0], 5)
        self.assertEqual(f.values.dtype, np.int64)


class BoolTest(DbTest):
    def setUp(self):
        pt.db['test'] = (pt.r10 + pt.halpha).rows[:5].astype(np.bool)

    def tearDown(self):
        del pt.db['test']

    def test_read_frame(self):
        f = pt.db['test']
        self.assertEqual(f.shape[1], 10)
        self.assertEqual(f.shape[0], 5)
        self.assertEqual(f.values.dtype, np.bool)


class SeriesTest(DbTest):
    def setUp(self):
        pt.db['test'] = (pt.r10 + pt.halpha).rows[:5].iloc[:, 0]

    def tearDown(self):
        del pt.db['test']

    def test_read(self):
        f = pt.db['test']
        self.assertEqual(f.shape[1], 1)
        self.assertEqual(f.shape[0], 5)


class AllNanSeriesTest(DbTest):
    KEY = 'all_nan'

    def setUp(self):
        self.index = pd.date_range('2019-01-01', periods=5, freq='B')
        pt.db[self.KEY] = pd.DataFrame(
            {'all_nan': np.full(len(self.index), np.nan)},
            index=self.index,
        )

    def tearDown(self):
        del pt.db[self.KEY]

    def test_all_nan_series_is_stored_over_its_full_range(self):
        result = pt.db[self.KEY]

        self.assertTrue(result.index.equals(self.index))
        self.assertTrue(result['all_nan'].isna().all())
        self.assertEqual(len(result), len(self.index))


class MultiIndexFrameTest(DbTest):
    def tearDown(self):
        del pt.db['test']

    def test_square(self):
        index = pd.MultiIndex.from_product(
            [pd.date_range('1/1/2019', periods=5, freq='B'), ['x', 'y', 'z']]
        )
        pt.db['test'] = pd.DataFrame(
            np.arange(45).astype('int64').reshape(15, 3),
            columns=['a', 'b', 'c'],
            index=index,
        )
        f = pt.db['test']
        f.loc['2019-01-07'].shape == (3, 3)
        f.loc['2019-01-07'].iloc[2, 2] == 44
        f.loc['2019-01-07', 'x']['a'] == 36

    def test_rect(self):
        index = pd.MultiIndex.from_product(
            [
                pd.date_range('1/1/2019', periods=5, freq='B'),
                ['x', 'y', 'z', 'aa', 'bb'],
            ]
        )
        pt.db['test'] = pd.DataFrame(
            np.arange(75).astype('int64').reshape(25, 3),
            columns=['a', 'b', 'c'],
            index=index,
        )
        f = pt.db['test']
        f.loc['2019-01-07'].shape == (5, 3)


class TestLastUpsample(unittest.TestCase):
    def test_quarterly_gaps_stop_carry_forward(self):
        source_range = pt.Periodicity.Q['2024-12-31':'2025-12-31'].expand()
        target_range = pt.Periodicity.M['2024-11-29':'2026-03-31'].expand()
        source = np.array([2.4, 2.5, np.nan, 3.0, np.nan])[:, None]
        original = source.copy()
        target = np.full((len(target_range), 1), np.nan)

        resample(target_range, target, source_range, source, ResampleMethod.LAST)

        expected = np.array(
            [np.nan, 2.4, 2.4, 2.4, 2.5, 2.5, 2.5]
            + [np.nan] * 3
            + [3.0] * 3
            + [np.nan] * 4
        )
        np.testing.assert_equal(target[:, 0], expected)
        np.testing.assert_equal(source, original)

    def test_unaligned_monthly_to_weekly(self):
        source_range = pt.Periodicity.M['2025-04-30':'2025-06-30'].expand()
        target_range = pt.Periodicity.F['2025-05-09':'2025-07-11'].expand()
        source = np.array([1.0, np.nan, 3.0])[:, None]
        target = np.full((len(target_range), 1), np.nan)

        resample(target_range, target, source_range, source, ResampleMethod.LAST)

        expected = np.array([1.0] * 3 + [np.nan] * 5 + [3.0] * 2)
        np.testing.assert_equal(target[:, 0], expected)

    def test_stops_at_next_period_beyond_source_range(self):
        source_range = pt.Periodicity.Q['2025-03-31':'2025-06-30']
        target_range = pt.Periodicity.M['2025-04-30':'2025-07-31'].expand()
        target = np.full((len(target_range), 1), np.nan)

        resample(
            target_range,
            target,
            source_range,
            np.array([[2.4]]),
            ResampleMethod.LAST,
        )

        np.testing.assert_equal(target[:, 0], [2.4, 2.4, np.nan, np.nan])


class TestResample(DbTest):
    # resample_* methods act on saved (Redis) columns when the stored periodicity
    # differs from the requested output periodicity.
    #
    # Dataset: Jan + Feb 1970, B-frequency.
    #   Jan (22 B days): values 1..21 for Jan1..Jan29, NaN for Jan30 (last B day).
    #   Feb (20 B days): values 1..20 for all Feb days (no NaNs).
    KEY = 'resample_test'

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        jan_idx = pt.periods.Periodicity.B[:22].to_index()  # Jan 1 – Jan 30
        feb_idx = pt.periods.Periodicity.B[22:42].to_index()  # Feb 2 – Feb 27
        jan_vals = list(range(1, 22)) + [np.nan]  # 1..21, then NaN on Jan 30
        feb_vals = list(range(1, 21))  # 1..20
        idx = jan_idx.append(feb_idx)
        vals = jan_vals + feb_vals
        s = pd.Series(vals, index=idx, name='v', dtype='float64')
        pt.db[cls.KEY] = s

    @classmethod
    def tearDownClass(cls):
        del pt.db[cls.KEY]

    def test_per_last(self):
        # LAST fills forward: Jan 30 is NaN so the filled value is Jan 29 = 21.
        result = (pt.load(self.KEY) + pt.set_periodicity('M')).rows[0:1:'M']
        self.assertEqual(result.iloc[0, 0], 21.0)

    def test_per_last_upsampling_preserves_source_gaps(self):
        key = self.KEY + '_quarterly'
        source_range = pt.Periodicity.Q['2024-12-31':'2025-09-30'].expand()
        pt.db[key] = pd.Series(
            [2.4, 2.5, np.nan, 3.0],
            index=source_range.to_index(),
            name='v',
        )
        try:
            result = (pt.load(key) + pt.set_periodicity('M')).rows[
                '2024-11-29':'2025-10-31'
            ]
            expected = pd.DataFrame(
                {'v': [np.nan] + [2.4] * 3 + [2.5] * 3 + [np.nan] * 3 + [3.0]},
                index=pt.Periodicity.M['2024-11-29':'2025-10-31'].to_index(),
            )
            pd.testing.assert_frame_equal(result, expected)
        finally:
            del pt.db[key]

    def test_per_lastnofill(self):
        # LAST_NOFILL: takes the raw value at Jan 30 = NaN (no forward fill).
        result = (
            pt.load(self.KEY) + pt.resample_lastnofill + pt.set_periodicity('M')
        ).rows[0:1:'M']
        self.assertTrue(np.isnan(result.iloc[0, 0]))

    def test_per_sum(self):
        # Feb values 1..20: sum = 210.
        # Request both months because first-period SUM is cumulative from the
        # fetched source range start.
        result = (pt.load(self.KEY) + pt.resample_sum + pt.set_periodicity('M')).rows[
            0:2:'M'
        ]
        self.assertEqual(result.iloc[1, 0], 210.0)

    def test_per_avg(self):
        # Feb mean of 1..20 = 10.5.
        # Request both months because first-period AVG is cumulative from the
        # fetched source range start.
        result = (pt.load(self.KEY) + pt.resample_avg + pt.set_periodicity('M')).rows[
            0:2:'M'
        ]
        self.assertAlmostEqual(result.iloc[1, 0], 10.5)

    def test_per_first(self):
        # First B day of Feb = 1.
        result = (pt.load(self.KEY) + pt.resample_first + pt.set_periodicity('M')).rows[
            1:2:'M'
        ]
        self.assertEqual(result.iloc[0, 0], 1.0)

    def test_per_min(self):
        # Feb min of 1..20 = 1.
        result = (pt.load(self.KEY) + pt.resample_min + pt.set_periodicity('M')).rows[
            1:2:'M'
        ]
        self.assertEqual(result.iloc[0, 0], 1.0)

    def test_per_max(self):
        # Feb max of 1..20 = 20. Request both months so the B range covers
        # only the correct data for each month.
        result = (pt.load(self.KEY) + pt.resample_max + pt.set_periodicity('M')).rows[
            0:2:'M'
        ]
        self.assertEqual(result.iloc[1, 0], 20.0)


class TestSaved(DbTest):
    KEY = 'saved_word_test'

    def setUp(self):
        pt.db[self.KEY] = (pt.r5 + pt.halpha).rows[:5]

    def tearDown(self):
        del pt.db[self.KEY]

    def test_load(self):
        # load() pushes columns from the DB onto the stack
        result = pt.load(self.KEY).rows[:5]
        self.assertEqual(result.shape, (5, 5))
        self.assertEqual(result.columns[0], 'a')
        self.assertEqual(result.iloc[-1, -1], 4.0)


if __name__ == '__main__':
    unittest.main()
