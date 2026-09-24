"""CPU regression for staging grid sends through the real prefill/NIXL path.

Backport of the sender-side grid contract from upstream PR #30545. No GPU or
transport is mocked into succeeding: tests inspect the actual queued chunks.
"""

import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.staging_buffer import (
    compute_grid_segments,
    staging_grid_tokens,
)
from sglang.srt.disaggregation.common.staging_handler import PrefillStagingStrategy
from sglang.srt.disaggregation.nixl.conn import NixlKVManager, NixlKVSender
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOM = 17


def make_request(total, prefix=0, page_size=1, staging=True, chunk_size=8192):
    mgr = object.__new__(NixlKVManager)
    mgr.enable_staging = staging
    mgr.enable_all_cp_ranks_for_transfer = False
    mgr.is_dummy_cp_rank = False
    mgr.disaggregation_mode = DisaggregationMode.PREFILL
    mgr.server_args = SimpleNamespace(
        chunked_prefill_size=chunk_size, enable_dsa_cache_layer_split=False
    )
    mgr.kv_buffer_tensors = {"page_size": page_size}
    mgr.kv_args = SimpleNamespace(state_types=[StateType.MAMBA])
    mgr._sender_room_lock = threading.RLock()
    mgr._staging_sender_rooms = {}
    mgr._prefetch_staging_reqs = Mock()
    mgr.transfer_queues = [queue.Queue()]
    mgr.req_to_decode_prefix_len = {ROOM: prefix}

    sender = object.__new__(NixlKVSender)
    sender.kv_mgr = mgr
    sender.bootstrap_room = ROOM
    sender.curr_idx = 0
    sender.chunk_id = 0
    sender.has_sent = False
    sender._send_failed = False
    sender._transfer_start_time = None
    sender._transfer_num_kv_indices = 0
    sender._transfer_num_state_indices = 0

    req = SimpleNamespace(
        rid="grid-test",
        req_pool_idx=0,
        origin_input_ids=list(range(total)),
        extend_range=SimpleNamespace(end=total),
        pending_bootstrap=True,
        metadata_buffer_index=3,
        disagg_kv_sender=sender,
        time_stats=Mock(),
    )
    bootstrap = object.__new__(PrefillBootstrapQueue)
    bootstrap.ensure_metadata_buffer = Mock(return_value=True)
    bootstrap.token_to_kv_pool = SimpleNamespace(page_size=page_size)
    assert bootstrap.finalize_bootstrap(req)

    scheduler = SimpleNamespace(
        enable_staging=staging,
        server_args=mgr.server_args,
        token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.arange(total, dtype=torch.int64).reshape(1, -1),
            req_index_to_mamba_index_mapping=torch.tensor([123]),
        ),
        disagg_metadata_buffers=Mock(),
        disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=mgr),
    )
    return scheduler, req, mgr


def send(scheduler, req, end, last=False):
    req.extend_range.end = end
    SchedulerDisaggregationPrefillMixin.send_kv_chunk(scheduler, req, last_chunk=last)


def chunks(mgr):
    return list(mgr.transfer_queues[0].queue)


class TestStagingPrefillGrid(CustomTestCase):
    def assert_complete(self, req, mgr, prefix, total, page_size=1):
        queued = chunks(mgr)
        self.assertEqual([c.chunk_id for c in queued], list(range(len(queued))))
        self.assertEqual(
            [c.is_last_chunk for c in queued], [False] * (len(queued) - 1) + [True]
        )
        actual = np.concatenate([c.prefill_kv_indices for c in queued])
        expected = np.arange(prefix, total, page_size) // page_size
        np.testing.assert_array_equal(actual, expected)
        cursor = 0
        grid_pages = PrefillStagingStrategy(mgr, None).full_chunk_pages
        for chunk in queued:
            self.assertEqual(chunk.index_slice.start, cursor)
            cursor += len(chunk.prefill_kv_indices)
            self.assertEqual(chunk.index_slice.stop, cursor)
            if mgr.enable_staging and len(chunk.prefill_kv_indices):
                self.assertEqual(
                    chunk.index_slice.start // grid_pages, (cursor - 1) // grid_pages
                )
        self.assertEqual(req.disagg_kv_sender._transfer_num_kv_indices, len(expected))
        self.assertEqual(req.start_send_idx, total)
        self.assertEqual(req.disagg_decode_prefix_len, prefix)
        self.assertTrue(req.disagg_kv_sender.has_sent)
        self.assertTrue(all(c.state_indices is None for c in queued[:-1]))
        np.testing.assert_array_equal(queued[-1].state_indices[0], np.array(123))
        self.assertEqual(req.disagg_kv_sender._transfer_num_state_indices, 1)

    def test_final_send_crossing_one_or_many_slots(self):
        for total in (1024, 2048, 8192, 8250, 8258, 8260, 16384, 32769):
            with self.subTest(total=total):
                scheduler, req, mgr = make_request(total)
                send(scheduler, req, total, last=True)
                self.assert_complete(req, mgr, 0, total)
                scheduler.disagg_metadata_buffers.set_buf.assert_called_once_with(req)

    def test_cached_prefix_plus_full_compute_chunk_defers_tail(self):
        scheduler, req, mgr = make_request(20000)
        send(scheduler, req, 8260)
        self.assertEqual(req.start_send_idx, 8192)
        self.assertEqual([len(c.prefill_kv_indices) for c in chunks(mgr)], [8192])
        self.assertFalse(req.disagg_kv_sender.has_sent)
        send(scheduler, req, 16452)
        send(scheduler, req, 20000, last=True)
        self.assert_complete(req, mgr, 0, 20000)

    def test_batch_budget_cut_and_repeated_no_progress_send(self):
        scheduler, req, mgr = make_request(18000)
        send(scheduler, req, 4000)
        send(scheduler, req, 4000)
        self.assertEqual(chunks(mgr), [])
        self.assertEqual(req.start_send_idx, 0)
        send(scheduler, req, 12192)
        self.assertEqual(req.start_send_idx, 8192)
        send(scheduler, req, 18000, last=True)
        self.assert_complete(req, mgr, 0, 18000)

    def test_decode_prefix_and_nonunit_page_sizes(self):
        for prefix, total, page_size, chunk_size in (
            (68, 20068, 1, 8192),
            (32, 20035, 16, 8192),
            (64, 1027, 16, 256),
        ):
            with self.subTest(prefix=prefix, page_size=page_size):
                scheduler, req, mgr = make_request(
                    total, prefix, page_size, chunk_size=chunk_size
                )
                send(scheduler, req, prefix + chunk_size + 66)
                send(scheduler, req, total, last=True)
                self.assert_complete(req, mgr, prefix, total, page_size)

    def test_decode_full_hit_sends_metadata_without_kv(self):
        scheduler, req, mgr = make_request(1024, prefix=1024)
        send(scheduler, req, 1024, last=True)
        self.assert_complete(req, mgr, 1024, 1024)
        self.assertEqual(len(chunks(mgr)), 1)
        self.assertEqual(len(chunks(mgr)[0].prefill_kv_indices), 0)

    def test_nonstaging_preserves_original_send_boundaries(self):
        scheduler, req, mgr = make_request(10000, staging=False)
        send(scheduler, req, 4000)
        send(scheduler, req, 10000, last=True)
        self.assertEqual([len(c.prefill_kv_indices) for c in chunks(mgr)], [4000, 6000])
        self.assert_complete(req, mgr, 0, 10000)
        mgr._prefetch_staging_reqs.assert_not_called()

    def test_grid_segments_cover_nonzero_start(self):
        self.assertEqual(
            compute_grid_segments(8190, 8290, 0, 8192), [(8190, 8192), (8192, 8290)]
        )
        self.assertEqual(
            compute_grid_segments(68, 8328, 68, 8192), [(68, 8260), (8260, 8328)]
        )
        self.assertEqual(compute_grid_segments(68, 68, 68, 8192), [(68, 68)])
        self.assertEqual(staging_grid_tokens(None, 16), 8192)

    def test_cp_filter_remains_inside_sender(self):
        all_pages = []
        for rank in (0, 1):
            scheduler, req, mgr = make_request(16400)
            mgr.enable_all_cp_ranks_for_transfer = True
            mgr.attn_cp_rank = rank
            mgr.attn_cp_size = 2
            send(scheduler, req, 16400, last=True)
            queued = chunks(mgr)
            self.assertEqual([c.chunk_id for c in queued], list(range(len(queued))))
            self.assertEqual(sum(c.is_last_chunk for c in queued), 1)
            all_pages.extend(
                np.concatenate([c.prefill_kv_indices for c in queued]).tolist()
            )
        self.assertEqual(sorted(all_pages), list(range(16400)))

    def test_fast_worker_cannot_finish_before_final_fragment(self):
        scheduler, req, mgr = make_request(8260)
        mgr.request_status = {ROOM: KVPoll.Transferring}
        mgr.transfer_infos = {ROOM: {}}
        mgr.update_status = lambda room, status: mgr.request_status.__setitem__(
            room, status
        )
        original_put = mgr.transfer_queues[0].put
        statuses = []

        def finish_immediately(chunk):
            original_put(chunk)
            mgr._finish_staging_sender_chunk(ROOM, chunk.chunk_id)
            statuses.append(mgr.request_status[ROOM])

        mgr.transfer_queues[0].put = finish_immediately
        send(scheduler, req, 8260, last=True)
        self.assertEqual(statuses, [KVPoll.Transferring, KVPoll.Success])

    def test_rebootstrap_resets_stable_grid_base(self):
        scheduler, req, _ = make_request(1024, prefix=68)
        scheduler.server_args.optimistic_prefill_attempts = 1
        scheduler.tree_cache = Mock()
        scheduler.disagg_prefill_bootstrap_queue.queue = []
        req.reset_for_retract = Mock()
        req.prefill_attempt_count = 1
        with patch(
            "sglang.srt.disaggregation.prefill.maybe_cache_unfinished_req"
        ), patch("sglang.srt.disaggregation.prefill.release_kv_cache"):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )
        self.assertEqual(req.start_send_idx, 0)
        self.assertEqual(req.disagg_decode_prefix_len, 0)
        self.assertTrue(req.pending_bootstrap)
