"""Basic CPU unit tests for NIXL disaggregation control paths."""

import signal
import struct
import sys
import threading
import types
import time
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.common.staging_buffer import StagingInvariantCounters
from sglang.srt.disaggregation.common.staging_handler import (
    DecodeStagingHandler,
    PrefillStagingContext,
)
from sglang.srt.disaggregation.common.utils import pack_int_lists
from sglang.srt.disaggregation.nixl.conn import (
    KVArgsRegisterInfo,
    NixlKVManager,
    NixlKVReceiver,
    NixlKVSender,
    StagingTransferCancelledError,
    TransferInfo,
    TransferKVChunk,
    TransferStatus,
)
from sglang.srt.disaggregation.utils import build_transfer_entry_pairs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=23, suite="base-a-test-cpu")


class NotificationFakeAgent:
    def __init__(self, messages):
        self.messages = messages

    def get_new_notifs(self):
        return {"peer": [msg.encode("ascii") for msg in self.messages]}


class StagingFakeAgent:
    def __init__(self, register_result=None):
        self.register_result = (
            register_result if register_result is not None else ["desc"]
        )
        self.register_memory_calls = []
        self.get_xfer_descs_calls = []
        self.initialize_xfer_calls = []
        self.transfer_calls = []

    def register_memory(self, addrs, mem_type):
        self.register_memory_calls.append((addrs, mem_type))
        return self.register_result

    def get_xfer_descs(self, reqs, mem_type):
        self.get_xfer_descs_calls.append((reqs, mem_type))
        return f"{mem_type}_{len(self.get_xfer_descs_calls)}"

    def initialize_xfer(self, *args):
        self.initialize_xfer_calls.append(args)
        return "handle"

    def transfer(self, handle):
        self.transfer_calls.append(handle)
        return "DONE"


class FakeQueue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


class FakeTensor:
    shape = (1, 1, 8)

    def element_size(self):
        return 2


class FakeStagingBuffer:
    def __init__(self, ptr=0x9000, size=1 << 20):
        self.ptr = ptr
        self.size = size

    def fits(self, required_bytes):
        return required_bytes <= self.size

    def get_ptr(self):
        return self.ptr


class FakeStagingAllocator:
    ALLOC_OVERSIZED = -2

    def max_attainable_extent(self):
        return getattr(self, "total_size", 1 << 40)


def _fake_staging_buffer_module(mock_gather=None):
    module = types.ModuleType("sglang.srt.disaggregation.common.staging_buffer")
    module.StagingAllocator = FakeStagingAllocator
    module.compute_head_slice_params = lambda *args: (0, 1, 0, 1)
    module.compute_staging_layout = lambda *args: (
        2,
        [args[4] * 64, args[4] * 64],
        args[4] * 128,
    )
    module.resolve_total_kv_heads = lambda kv_args, attn_tp_size: 2
    module.gather_all_layers_to_staging = mock_gather or MagicMock()
    return module


class TestNixlTransferInfo(CustomTestCase):
    def test_from_zmq_parses_required_fields(self):
        kv_indices = np.array([3, 5, 8], dtype=np.int32)
        state_indices = [[1, 2], [], [9]]
        msg = [
            b"7",
            b"127.0.0.1",
            b"12345",
            b"decode_agent",
            kv_indices.tobytes(),
            b"4",
            b"2",
            pack_int_lists(state_indices, "i"),
            b"11",
        ]

        info = TransferInfo.from_zmq(msg)

        self.assertEqual(info.room, 7)
        self.assertEqual(info.endpoint, "127.0.0.1")
        self.assertEqual(info.dst_port, 12345)
        self.assertEqual(info.agent_name, "decode_agent")
        np.testing.assert_array_equal(info.dst_kv_indices, kv_indices)
        self.assertEqual(info.dst_aux_index, 4)
        self.assertEqual(info.required_dst_info_num, 2)
        self.assertEqual(info.dst_state_indices, state_indices)
        self.assertEqual(info.decode_prefix_len, 11)

    def test_from_zmq_defaults_optional_fields(self):
        info = TransferInfo.from_zmq(
            [
                b"8",
                b"127.0.0.1",
                b"12346",
                b"agent",
                np.array([1], dtype=np.int32).tobytes(),
                b"0",
                b"1",
            ]
        )

        self.assertEqual(info.dst_state_indices, [])
        self.assertIsNone(info.decode_prefix_len)

    def test_decode_radix_full_hit_is_not_dummy(self):
        info = TransferInfo.from_zmq(
            [
                b"9",
                b"127.0.0.1",
                b"12347",
                b"agent",
                np.array([], dtype=np.int32).tobytes(),
                b"2",
                b"1",
                b"",
                b"128",
            ]
        )

        self.assertFalse(info.is_dummy())

    def test_empty_indices_without_decode_prefix_is_dummy(self):
        info = TransferInfo.from_zmq(
            [
                b"10",
                b"127.0.0.1",
                b"12348",
                b"agent",
                np.array([], dtype=np.int32).tobytes(),
                b"2",
                b"1",
                b"",
                b"0",
            ]
        )

        self.assertTrue(info.is_dummy())


class TestNixlKVArgsRegisterInfo(CustomTestCase):
    def test_from_zmq_preserves_unsigned_pointers_and_optional_fields(self):
        high_ptr = 0xFFFF_81AB_54E0_1000
        kv_ptrs = [high_ptr, high_ptr + 0x1000]
        aux_ptrs = [0x1000, 0x2000]
        state_ptrs = [[high_ptr + 0x2000], [high_ptr + 0x3000, high_ptr + 0x4000]]
        state_item_lens = [[64], [128, 256]]
        state_dims = [[16], [32, 64]]
        staging_ptr = high_ptr + 0x5000

        msg = [
            b"None",
            b"10.0.0.2",
            b"23456",
            b"agent_with_large_ptr",
            b"metadata",
            b"".join(struct.pack("Q", ptr) for ptr in kv_ptrs),
            b"".join(struct.pack("Q", ptr) for ptr in aux_ptrs),
            pack_int_lists(state_ptrs, "Q"),
            b"3",
            b"4",
            b"1",
            b"1024",
            pack_int_lists(state_item_lens, "I"),
            pack_int_lists(state_dims, "I"),
            struct.pack("Q", staging_ptr),
            b"1048576",
            b"64",
            b"DRAM,DRAM",
            b"".join(struct.pack("Q", item_len) for item_len in [1024, 2048]),
        ]

        info = KVArgsRegisterInfo.from_zmq(msg)

        self.assertEqual(info.room, "None")
        self.assertEqual(info.endpoint, "10.0.0.2")
        self.assertEqual(info.dst_port, 23456)
        self.assertEqual(info.agent_name, "agent_with_large_ptr")
        self.assertEqual(info.agent_metadata, b"metadata")
        self.assertEqual(info.dst_kv_ptrs, kv_ptrs)
        self.assertEqual(info.dst_aux_ptrs, aux_ptrs)
        self.assertEqual(info.dst_state_data_ptrs, state_ptrs)
        self.assertEqual(info.gpu_id, 3)
        self.assertEqual(info.decode_tp_size, 4)
        self.assertEqual(info.decode_tp_rank, 1)
        self.assertEqual(info.dst_kv_item_len, 1024)
        self.assertEqual(info.dst_kv_item_lens, [1024, 2048])
        self.assertEqual(info.dst_num_slots, 64)
        self.assertEqual(info.dst_kv_mem_kinds, ["DRAM", "DRAM"])
        self.assertEqual(info.dst_state_item_lens, state_item_lens)
        self.assertEqual(info.dst_state_dim_per_tensor, state_dims)
        self.assertIsNotNone(info.staging)
        self.assertEqual(info.staging.base_ptr, staging_ptr)
        self.assertEqual(info.staging.total_size, 1048576)

    def test_from_zmq_allows_missing_state_and_staging_fields(self):
        msg = [
            b"None",
            b"10.0.0.3",
            b"23457",
            b"agent",
            b"metadata",
            struct.pack("Q", 0x1000),
            struct.pack("Q", 0x2000),
            b"",
            b"0",
            b"1",
            b"0",
            b"256",
        ]

        info = KVArgsRegisterInfo.from_zmq(msg)

        self.assertEqual(info.dst_state_data_ptrs, [])
        self.assertEqual(info.dst_state_item_lens, [])
        self.assertEqual(info.dst_state_dim_per_tensor, [])
        self.assertEqual(info.dst_kv_item_lens, [256])
        self.assertIsNone(info.staging)


class TestNixlTransferStatus(CustomTestCase):
    def test_not_done_until_aux_and_expected_count_arrive(self):
        status = TransferStatus()

        self.assertFalse(status.is_done())

        status.received_aux = True
        self.assertFalse(status.is_done())

        status.num_pp_ranks_expected = 1
        self.assertFalse(status.is_done())

        status.expected_kvs_per_pp[0] = 1
        self.assertFalse(status.is_done())

        status.received_kvs_per_pp[0].add(0)
        self.assertTrue(status.is_done())

    def test_zero_kv_aux_only_completion(self):
        status = TransferStatus()
        status.received_aux = True
        status.num_pp_ranks_expected = 1
        status.expected_kvs_per_pp[0] = 0

        self.assertTrue(status.is_done())

    def test_multi_pp_requires_each_rank_expected_chunks(self):
        status = TransferStatus()
        status.received_aux = True
        status.num_pp_ranks_expected = 2
        status.expected_kvs_per_pp[0] = 1
        status.received_kvs_per_pp[0].add(0)

        self.assertFalse(status.is_done())

        status.expected_kvs_per_pp[1] = 2
        status.received_kvs_per_pp[1].update({0, 1})
        self.assertTrue(status.is_done())

    def test_state_required_completion_waits_for_all_pp_ranks(self):
        status = TransferStatus()
        status.received_aux = True
        status.num_pp_ranks_expected = 2
        status.expected_kvs_per_pp[0] = 0
        status.expected_kvs_per_pp[1] = 0
        status.expects_state = True

        self.assertFalse(status.is_done())

        status.received_state_per_pp.add(0)
        self.assertFalse(status.is_done())

        status.received_state_per_pp.add(1)
        self.assertTrue(status.is_done())


class TestNixlKVSenderChunkPolicy(CustomTestCase):
    def test_last_zero_page_chunk_is_sent_for_aux_only_completion(self):
        sender = object.__new__(NixlKVSender)

        self.assertTrue(sender.should_send_kv_chunk(0, last_chunk=True))
        self.assertFalse(sender.should_send_kv_chunk(0, last_chunk=False))
        self.assertTrue(sender.should_send_kv_chunk(3, last_chunk=False))


class TestNixlAbortHandling(CustomTestCase):
    def _make_manager(self, request_status=None):
        mgr = object.__new__(NixlKVManager)
        mgr.transfer_source_rank = 0
        mgr.request_status = dict(request_status or {})
        mgr.enable_staging = False
        mgr._sender_room_lock = threading.RLock()
        mgr._staging_sender_rooms = {}
        mgr._connect = MagicMock()
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        return mgr

    def test_sender_failure_notifies_decode_with_staging_fail(self):
        from sglang.srt.utils.network import NetworkAddress

        mgr = self._make_manager({17: KVPoll.Transferring})
        mgr.enable_staging = True
        mgr.transfer_infos = {
            17: {"decode-a": SimpleNamespace(endpoint="127.0.0.1", dst_port=5555)}
        }
        sock = MagicMock()
        ep = NetworkAddress("127.0.0.1", 5555).to_tcp()
        mgr._staging_ctx = SimpleNamespace(prefetch_sockets={ep: sock})
        mgr.agent = SimpleNamespace(name="prefill-rank0")
        mgr.transfer_source_rank = 1
        mgr.kv_args = SimpleNamespace(engine_rank=1)

        mgr._report_room_stopped(17, "boom")
        mgr._report_room_stopped(17, "boom again")  # deduplicated per room

        sock.send_multipart.assert_called_once_with(
            [b"STAGING_FAIL", b"17", b"boom", b"prefill-rank0", b"1"]
        )

        # The scheduler's failure cleanup may pop transfer_infos before the
        # worker reports; the cached peer snapshot still reaches decode.
        mgr._staging_room_peers = {18: dict(mgr.transfer_infos[17])}
        mgr._staging_fail_reported = {}
        mgr._report_room_stopped(18, "late")
        self.assertEqual(sock.send_multipart.call_count, 2)
        self.assertEqual(sock.send_multipart.call_args.args[0][1], b"18")
        self.assertNotIn(18, mgr._staging_room_peers)

    def test_staging_socket_sends_are_serialized_across_threads(self):
        # Transfer workers (STAGING_FAIL) and the scheduler (STAGING_REQ
        # prefetch) share one PUSH socket per decode; concurrent
        # send_multipart calls interleave frames on the wire.
        from sglang.srt.disaggregation.common.staging_handler import (
            send_staging_fail,
        )
        from sglang.srt.utils.network import NetworkAddress

        inside = threading.Event()
        overlaps = []

        class Sock:
            def send_multipart(self, frames):
                if inside.is_set():
                    overlaps.append(frames)
                inside.set()
                time.sleep(0.002)
                inside.clear()

        ep = NetworkAddress("127.0.0.1", 5555).to_tcp()
        sockets = {ep: Sock()}
        infos = {"d": SimpleNamespace(endpoint="127.0.0.1", dst_port=5555)}

        def worker(room):
            for _ in range(20):
                send_staging_fail(room, {room: infos}, sockets, "x", "a", 0)

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(overlaps, [])

    def test_staging_fail_message_fails_staging_room_immediately(self):
        mgr = self._make_manager({17: KVPoll.WaitingForInput})
        handler = MagicMock()
        handler.is_staging_room.return_value = True
        mgr._staging_handler = handler

        mgr._handle_staging_fail(
            [b"STAGING_FAIL", b"17", b"prefill boom", b"prefill-rank0", b"1"]
        )

        handler.fail_staging_room_from_peer.assert_called_once()
        call = handler.fail_staging_room_from_peer.call_args
        self.assertEqual(call.args[0], 17)
        self.assertEqual(call.args[2], "prefill-rank0")
        self.assertEqual(call.args[3], 1)
        reason = call.args[1]
        self.assertIn("prefill-transfer-failed", reason)
        # Must not read as a "[STAGING_*]" invariant violation, which would
        # fail-stop the decode on the first prefill-reported failure.
        self.assertFalse(reason.startswith("[STAGING_"))
        self.assertNotIn("[STAGING_", reason)

    def test_staging_fail_message_fails_plain_room_via_status(self):
        mgr = self._make_manager({17: KVPoll.WaitingForInput})
        mgr._staging_handler = None

        mgr._handle_staging_fail([b"STAGING_FAIL", b"17", b"prefill boom"])

        self.assertEqual(mgr.request_status[17], KVPoll.Failed)
        self.assertIn("prefill-transfer-failed", mgr.failure_records[17])
        # Unknown rooms are held until registration, then fail immediately.
        mgr._handle_staging_fail([b"STAGING_FAIL", b"99", b"early", b"rank0"])
        self.assertNotIn(99, mgr.request_status)
        mgr._staging_ctx = SimpleNamespace(room_bootstrap={}, room_receivers={})
        receiver = SimpleNamespace(conclude_state=None)
        mgr.register_staging_room_bootstrap(99, [], receiver)
        self.assertEqual(mgr.request_status[99], KVPoll.Failed)
        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        self.assertIn("early", mgr.failure_records[99])

    def test_given_known_incomplete_room_when_abort_arrives_then_room_fails_without_ack(
        self,
    ):
        mgr = self._make_manager({11: KVPoll.WaitingForInput})

        handled = mgr._handle_abort_notification(
            [b"ABORT", b"11", b"127.0.0.1", b"5555"]
        )

        self.assertTrue(handled)
        self.assertEqual(mgr.request_status[11], KVPoll.Failed)
        self.assertEqual(
            mgr.failure_records[11],
            "Aborted by decode-side abort notification.",
        )
        mgr._connect.assert_not_called()

    def test_given_successful_room_when_abort_arrives_then_status_is_preserved(self):
        mgr = self._make_manager({12: KVPoll.Success})

        handled = mgr._handle_abort_notification(
            [b"ABORT", b"12", b"127.0.0.1", b"5556"]
        )

        self.assertTrue(handled)
        self.assertEqual(mgr.request_status[12], KVPoll.Success)
        self.assertEqual(mgr.failure_records, {})
        mgr._connect.assert_not_called()

    def test_given_unknown_room_when_abort_arrives_then_status_remains_absent(self):
        mgr = self._make_manager()

        handled = mgr._handle_abort_notification(
            [b"ABORT", b"14", b"127.0.0.1", b"5557"]
        )

        self.assertTrue(handled)
        self.assertNotIn(14, mgr.request_status)
        self.assertEqual(mgr.failure_records, {})
        mgr._connect.assert_not_called()

    def test_given_malformed_abort_when_handled_then_no_exception_or_ack(self):
        mgr = self._make_manager({13: KVPoll.WaitingForInput})

        handled = mgr._handle_abort_notification(
            [b"ABORT", b"invalid-room", b"127.0.0.1", b"5558"]
        )

        self.assertTrue(handled)
        self.assertEqual(mgr.request_status[13], KVPoll.WaitingForInput)
        self.assertEqual(mgr.failure_records, {})
        mgr._connect.assert_not_called()


class TestNixlUpdateStatus(CustomTestCase):
    def _make_manager(self, request_status):
        mgr = object.__new__(NixlKVManager)
        mgr.transfer_source_rank = 0
        mgr.request_status = dict(request_status)
        return mgr

    def test_given_failed_room_when_status_is_promoted_then_failed_is_preserved(self):
        for status in (KVPoll.Transferring, KVPoll.Success):
            with self.subTest(status=status):
                mgr = self._make_manager({17: KVPoll.Failed})

                mgr.update_status(17, status)

                self.assertEqual(mgr.request_status[17], KVPoll.Failed)

    def test_given_missing_room_when_failed_update_arrives_then_room_is_not_resurrected(
        self,
    ):
        mgr = self._make_manager({})

        mgr.update_status(18, KVPoll.Failed)

        self.assertNotIn(18, mgr.request_status)


class TestNixlTransferWorker(CustomTestCase):
    def _make_manager(self, room):
        mgr = object.__new__(NixlKVManager)
        mgr.transfer_source_rank = 0
        mgr.request_status = {room: KVPoll.WaitingForInput}
        mgr.transfer_infos = {
            room: {
                "agent": TransferInfo(
                    room=room,
                    endpoint="127.0.0.1",
                    dst_port=5555,
                    agent_name="agent",
                    dst_kv_indices=np.array([2], dtype=np.int32),
                    dst_aux_index=0,
                    required_dst_info_num=1,
                    dst_state_indices=[],
                )
            }
        }
        mgr.decode_kv_args_table = {
            "agent": SimpleNamespace(
                decode_tp_size=1,
                dst_kv_ptrs=[0],
                dst_aux_ptrs=[0],
                gpu_id=0,
                staging=None,
                kv_xfer_segments=None,
                dst_homogeneous_mem_kind="VRAM",
            )
        }
        mgr.req_to_decode_prefix_len = {room: 4}
        mgr.enable_staging = False
        mgr._staging_ctx = None
        mgr._sender_room_lock = threading.RLock()
        mgr._staging_sender_rooms = {}
        mgr.is_mla_backend = False
        mgr.attn_tp_size = 1
        mgr.kv_args = SimpleNamespace(engine_rank=0)
        mgr.exceptions = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}

        def check_xfer_state(_handle):
            mgr.update_status(room, KVPoll.Failed)
            return "DONE"

        mgr.agent = SimpleNamespace(check_xfer_state=check_xfer_state)
        return mgr

    def _make_chunk(self, room, prefill_kv_indices, is_last_chunk):
        return TransferKVChunk(
            room=room,
            prefill_kv_indices=np.array(prefill_kv_indices, dtype=np.int32),
            index_slice=slice(0, len(prefill_kv_indices)),
            is_last_chunk=is_last_chunk,
            chunk_id=0,
            prefill_aux_index=0 if is_last_chunk else None,
            state_indices=None,
        )

    def _run_worker_once(self, mgr, chunk):
        queue = SimpleNamespace(get=MagicMock(side_effect=[chunk, SystemExit()]))
        with self.assertRaises(SystemExit):
            mgr.transfer_worker(queue)

    def test_staging_peer_without_local_strategy_fails_closed(self):
        room = 20
        mgr = self._make_manager(room)
        mgr.enable_staging = True
        mgr.attn_tp_size = 2
        mgr.decode_kv_args_table["agent"].staging = SimpleNamespace(
            base_ptr=0x8000, total_size=4096
        )
        mgr.send_kvcache_slice = MagicMock(return_value="slice_handle")
        chunk = self._make_chunk(room, [1], is_last_chunk=False)

        self._run_worker_once(mgr, chunk)

        self.assertEqual(mgr.request_status[room], KVPoll.Failed)
        self.assertIn("STAGING_STRATEGY_MISSING", mgr.failure_records[room])
        mgr.send_kvcache_slice.assert_not_called()

    def test_given_last_chunk_aborts_mid_transfer_when_worker_finishes_then_failed_status_is_preserved(
        self,
    ):
        room = 21
        mgr = self._make_manager(room)
        mgr.send_aux = MagicMock(return_value="aux_handle")
        chunk = self._make_chunk(room, [], is_last_chunk=True)

        self._run_worker_once(mgr, chunk)

        self.assertEqual(mgr.request_status[room], KVPoll.Failed)
        self.assertNotIn(room, mgr.transfer_infos)
        self.assertNotIn(room, mgr.req_to_decode_prefix_len)

    def test_given_non_last_chunk_aborts_mid_transfer_when_worker_finishes_then_failed_status_is_preserved(
        self,
    ):
        room = 22
        mgr = self._make_manager(room)
        mgr.send_kvcache = MagicMock(return_value="kv_handle")
        chunk = self._make_chunk(room, [1], is_last_chunk=False)

        self._run_worker_once(mgr, chunk)

        self.assertEqual(mgr.request_status[room], KVPoll.Failed)
        self.assertIn(room, mgr.transfer_infos)
        self.assertIn(room, mgr.req_to_decode_prefix_len)

    def _make_staging_manager(self, room, abort_mid_transfer):
        from sglang.srt.disaggregation.common.staging_handler import (
            PrefillStagingContext,
        )

        mgr = self._make_manager(room)
        mgr.enable_staging = True
        mgr._staging_ctx = PrefillStagingContext()
        mgr._staging_room_peers = {room: dict(mgr.transfer_infos[room])}
        mgr._register_staging_sender_chunk(room, 0, True)
        mgr.send_aux = MagicMock(return_value="aux")
        mgr.agent.release_xfer_handle = MagicMock()
        if not abort_mid_transfer:
            mgr.agent.check_xfer_state = MagicMock(return_value="DONE")
        mgr._report_room_stopped = MagicMock()
        return mgr

    def test_staging_success_releases_cached_peer_snapshot(self):
        room = 23
        mgr = self._make_staging_manager(room, abort_mid_transfer=False)

        self._run_worker_once(mgr, self._make_chunk(room, [], is_last_chunk=True))

        self.assertEqual(mgr.request_status[room], KVPoll.Success)
        self.assertNotIn(room, mgr._staging_room_peers)
        self.assertNotIn(room, mgr.transfer_infos)
        mgr._report_room_stopped.assert_not_called()

    def test_staging_abort_during_last_transfer_reports_stopped(self):
        # The room is marked Failed while the last chunk's handle is in
        # flight; when the handle completes this rank has nothing of the room
        # in flight and must say so (decode's deferred reclaim waits for it).
        room = 24
        mgr = self._make_staging_manager(room, abort_mid_transfer=True)

        self._run_worker_once(mgr, self._make_chunk(room, [], is_last_chunk=True))

        self.assertEqual(mgr.request_status[room], KVPoll.Failed)
        mgr._report_room_stopped.assert_called_once()
        self.assertIn(room, mgr._staging_room_peers)  # kept for the report

    def test_staging_room_cleared_while_chunk_in_flight_reports_when_done(self):
        # NixlKVSender.clear() after a failure removed the room's status and
        # fence while this chunk was in flight; the worker still reports.
        room = 25
        mgr = self._make_staging_manager(room, abort_mid_transfer=False)
        mgr._staging_sender_rooms.pop(room)
        mgr.request_status.pop(room)
        mgr._mark_staging_stop_pending(room)

        self._run_worker_once(mgr, self._make_chunk(room, [], is_last_chunk=True))

        mgr._report_room_stopped.assert_called_once()
        self.assertNotIn(room, mgr.request_status)

    def test_queued_chunk_of_cleared_failed_room_reports_stopped(self):
        room = 26
        mgr = self._make_staging_manager(room, abort_mid_transfer=False)
        mgr.request_status.pop(room)
        mgr.transfer_infos.pop(room)
        mgr._mark_staging_stop_pending(room)
        mgr.send_aux = MagicMock(side_effect=AssertionError("must not transfer"))

        self._run_worker_once(mgr, self._make_chunk(room, [], is_last_chunk=True))

        mgr._report_room_stopped.assert_called_once()

    def test_stop_pending_mark_is_consumed_by_the_report(self):
        room = 27
        mgr = self._make_manager(room)
        mgr.enable_staging = False
        mgr._mark_staging_stop_pending(room)
        self.assertTrue(mgr._staging_stop_is_pending(room))
        mgr._report_room_stopped(room, "x")
        self.assertFalse(mgr._staging_stop_is_pending(room))


class TestNixlNotifications(CustomTestCase):
    def _make_manager(self, messages, required=None):
        mgr = object.__new__(NixlKVManager)
        mgr.transfer_source_rank = 0
        mgr.agent = NotificationFakeAgent(messages)
        mgr.transfer_statuses = defaultdict(TransferStatus)
        mgr.required_prefill_response_num_table = required or {}
        mgr.enable_staging = False
        mgr._staging_handler = None
        mgr._chunk_writer_counts = defaultdict(lambda: defaultdict(set))
        return mgr

    def test_kv_last_notification_sets_expected_count(self):
        mgr = self._make_manager(["5_kv_2_1_0"])

        mgr.update_transfer_status()

        status = mgr.transfer_statuses[5]
        self.assertEqual(status.received_kvs_per_pp[0], {2})
        self.assertEqual(status.expected_kvs_per_pp[0], 3)
        self.assertEqual(status.num_pp_ranks_expected, 1)

    def test_staging_notification_uses_outer_peer_and_engine_rank(self):
        mgr = self._make_manager(["5_stg_0_1_0_2_4_8_agent_with_underscores"])
        calls = []
        mgr._handle_staging_chunk_arrived = lambda *args: (
            calls.append(args) or (True, False)
        )

        mgr.update_transfer_status()

        self.assertEqual(calls, [(5, 2, 4, 8, 0, "peer")])
        status = mgr.transfer_statuses[5]
        self.assertEqual(status.received_kvs_per_pp[0], {0})
        self.assertEqual(status.expected_kvs_per_pp[0], 1)

    def test_rejected_staging_interval_has_no_completion_side_effect(self):
        mgr = self._make_manager(["5_stg_0_1_0_2_4_8_decode"])
        mgr._handle_staging_chunk_arrived = MagicMock(return_value=(False, False))

        mgr.update_transfer_status()

        status = mgr.transfer_statuses[5]
        self.assertEqual(status.received_kvs_per_pp[0], set())
        self.assertNotIn(0, status.expected_kvs_per_pp)

    def test_aux_nokv_marks_zero_expected_chunks_for_pp_rank(self):
        mgr = self._make_manager(["6_aux_nokv_3"], required={6: 4})

        mgr.update_transfer_status()

        status = mgr.transfer_statuses[6]
        self.assertTrue(status.received_aux)
        self.assertEqual(status.expected_kvs_per_pp[3], 0)
        self.assertEqual(status.num_pp_ranks_expected, 4)

    def test_state_notification_marks_pp_rank(self):
        mgr = self._make_manager(["7_state_2"])

        mgr.update_transfer_status()

        self.assertEqual(mgr.transfer_statuses[7].received_state_per_pp, {2})

    def test_aux_nokv_allows_full_hit_completion(self):
        mgr = self._make_manager(["8_aux_nokv_0"], required={8: 1})

        mgr.update_transfer_status()

        self.assertTrue(mgr.transfer_statuses[8].is_done())


class TestNixlReceiverPoll(CustomTestCase):
    def _make_receiver(self, status=KVPoll.WaitingForInput):
        mgr = MagicMock()
        mgr.waiting_timeout = 5
        mgr.check_status.return_value = status
        mgr.transfer_statuses = {}
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.addr_to_rooms_tracker["prefill:8998"].add(11)

        receiver = object.__new__(NixlKVReceiver)
        receiver.kv_mgr = mgr
        receiver.bootstrap_room = 11
        receiver.bootstrap_addr = "prefill:8998"
        receiver.started_transfer = False
        receiver.init_time = None
        receiver.conclude_state = None
        receiver.abort_notified = False
        return receiver, mgr

    def test_returns_existing_conclude_state_without_polling_manager(self):
        receiver, mgr = self._make_receiver()
        receiver.conclude_state = KVPoll.Success

        self.assertEqual(receiver.poll(), KVPoll.Success)
        mgr.check_status.assert_not_called()

    def test_returns_bootstrap_status_before_transfer_starts(self):
        receiver, mgr = self._make_receiver(status=KVPoll.Bootstrapping)

        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        mgr.update_transfer_status.assert_not_called()

    def test_manager_success_or_failed_status_is_terminal(self):
        for terminal_status in (KVPoll.Success, KVPoll.Failed):
            receiver, _ = self._make_receiver(status=terminal_status)

            self.assertEqual(receiver.poll(), terminal_status)
            self.assertEqual(receiver.conclude_state, terminal_status)

    @patch("sglang.srt.disaggregation.nixl.conn.time.time")
    def test_waiting_timeout_records_failure(self, mock_time):
        mock_time.return_value = 20.0
        receiver, mgr = self._make_receiver(status=KVPoll.WaitingForInput)
        receiver.started_transfer = True
        receiver.init_time = 10.0

        self.assertEqual(receiver.poll(), KVPoll.Failed)
        mgr.record_failure.assert_called_once()
        self.assertIn("timed out", mgr.record_failure.call_args[0][1])
        mgr.update_status.assert_called_once_with(11, KVPoll.Failed)

    @patch("sglang.srt.disaggregation.nixl.conn.time.time")
    def test_transfer_done_returns_success_and_cleans_room_state(self, mock_time):
        mock_time.return_value = 12.0
        receiver, mgr = self._make_receiver(status=KVPoll.WaitingForInput)
        receiver.started_transfer = True
        receiver.init_time = 10.0
        status = TransferStatus()
        status.received_aux = True
        status.num_pp_ranks_expected = 1
        status.expected_kvs_per_pp[0] = 0
        mgr.transfer_statuses = {11: status}
        mgr.check_transfer_done.return_value = True

        self.assertEqual(receiver.poll(), KVPoll.Success)
        self.assertNotIn(11, mgr.transfer_statuses)
        self.assertNotIn(11, mgr.addr_to_rooms_tracker["prefill:8998"])
        self.assertEqual(receiver.conclude_state, KVPoll.Success)


class TestNixlNodeFailure(CustomTestCase):
    def _make_manager(self):
        mgr = object.__new__(NixlKVManager)
        mgr.transfer_source_rank = 0
        mgr.connection_lock = threading.Lock()
        # Connection keys are "{addr}_{dp_rank}_{cp_rank}_{tp_rank}".
        mgr.connection_pool = {
            "10.0.0.1:8998_0_0_0": [{"rank_ip": "10.0.0.1"}],
            "10.0.0.1:8998_0_0_1": [{"rank_ip": "10.0.0.1"}],
            "10.0.0.2:8998_0_0_0": [{"rank_ip": "10.0.0.2"}],
        }
        mgr.prefill_info_table = {
            "10.0.0.1:8998": object(),
            "10.0.0.2:8998": object(),
        }
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.addr_to_rooms_tracker["10.0.0.1:8998"] = {3, 4, 5}
        mgr.request_status = {
            3: KVPoll.WaitingForInput,
            4: KVPoll.Transferring,
            5: KVPoll.Success,
        }
        mgr.failure_records = {}
        mgr.failure_lock = threading.Lock()
        mgr.enable_staging = False
        mgr._staging_handler = None
        mgr.update_status = CommonKVManager.update_status.__get__(mgr, CommonKVManager)
        mgr.check_status = CommonKVManager.check_status.__get__(mgr, CommonKVManager)
        mgr.record_failure = CommonKVManager.record_failure.__get__(
            mgr, CommonKVManager
        )
        return mgr

    def test_handle_node_failure_removes_connections_and_marks_pending_rooms(self):
        mgr = self._make_manager()

        mgr._handle_node_failure("10.0.0.1:8998")

        self.assertNotIn("10.0.0.1:8998_0_0_0", mgr.connection_pool)
        self.assertNotIn("10.0.0.1:8998_0_0_1", mgr.connection_pool)
        self.assertIn("10.0.0.2:8998_0_0_0", mgr.connection_pool)
        self.assertNotIn("10.0.0.1:8998", mgr.prefill_info_table)
        self.assertNotIn("10.0.0.1:8998", mgr.addr_to_rooms_tracker)
        self.assertEqual(mgr.request_status[3], KVPoll.Failed)
        self.assertEqual(mgr.request_status[4], KVPoll.Failed)
        self.assertEqual(mgr.request_status[5], KVPoll.Success)
        self.assertIn(3, mgr.failure_records)
        self.assertIn(4, mgr.failure_records)
        self.assertNotIn(5, mgr.failure_records)

    def test_late_failed_update_does_not_resurrect_cleared_room(self):
        mgr = object.__new__(CommonKVManager)
        mgr.request_status = {}

        CommonKVManager.update_status(mgr, 9, KVPoll.Failed)

        self.assertNotIn(9, mgr.request_status)


class TestNixlPipelineKV(CustomTestCase):
    def test_prepared_transfer_targets_each_pipeline_layer(self):
        for pp_size in (1, 2, 4):
            count = 48 // pp_size
            for rank in range(pp_size):
                with self.subTest(pp_size=pp_size, rank=rank):
                    layers = list(range(rank * count, (rank + 1) * count))
                    mgr = object.__new__(NixlKVManager)
                    mgr.enable_staging = False
                    mgr.pp_size = pp_size
                    mgr.attn_tp_size = 1
                    mgr.is_mla_backend = False
                    mgr.src_mem_kind = "VRAM"
                    mgr.prep_handles = {}
                    mgr._num_slots_src = 100
                    mgr.kv_args = SimpleNamespace(
                        kv_layer_ids=layers * 2,
                        kv_item_lens=[64] * (count * 2),
                        kv_data_ptrs=list(range(count * 2)),
                        gpu_id=0,
                    )
                    mgr._init_equal_tp_prep_handle = MagicMock()
                    peer = SimpleNamespace(
                        agent_name="decode",
                        decode_tp_size=1,
                        dst_kv_layer_ids=list(range(48)) * 2,
                        dst_kv_item_lens=[64] * 96,
                        dst_kv_mem_kinds=["VRAM"] * 96,
                        dst_kv_ptrs=list(range(96)),
                        dst_num_slots=200,
                        gpu_id=0,
                    )
                    mgr._prepare_payload_xfer(peer)
                    call = mgr._init_equal_tp_prep_handle.call_args
                    self.assertEqual(
                        call.args[1], layers + [x + 48 for x in layers]
                    )
                    self.assertEqual(
                        call.kwargs["kv_data_lens"], [12800] * (count * 2)
                    )

    def test_stale_decode_metadata_fails_before_transfer(self):
        for dst_ids in ([], [0, 1, 0, 1], [24]):
            with self.subTest(dst_ids=dst_ids):
                with self.assertRaises(RuntimeError):
                    build_transfer_entry_pairs([24, 25, 24, 25], dst_ids, 4, 8)

    def test_non_pipeline_speculative_peer_preserves_positional_pairing(self):
        self.assertEqual(
            build_transfer_entry_pairs([0, 1], [], 2, 3, True), [(0, 0), (1, 1)]
        )

    def test_completion_waits_for_every_pipeline_source(self):
        status = TransferStatus(num_pp_ranks_expected=2, received_aux=True)
        status.received_kvs_per_pp[0].add(0)
        status.expected_kvs_per_pp[0] = 1
        self.assertFalse(status.is_done())
        status.received_kvs_per_pp[1].add(0)
        status.expected_kvs_per_pp[1] = 1
        self.assertTrue(status.is_done())


class TestNixlStaging(CustomTestCase):
    def _make_manager(self, agent=None):
        mgr = object.__new__(NixlKVManager)
        mgr.transfer_source_rank = 0
        mgr.agent = agent or StagingFakeAgent()
        mgr.attn_tp_size = 2
        mgr.is_mla_backend = False
        mgr.kv_args = SimpleNamespace(
            gpu_id=1,
            engine_rank=1,
            page_size=2,
            total_kv_head_num=2,
            kv_head_num=1,
        )
        mgr.transfer_source_rank = 1
        mgr.server_args = SimpleNamespace(chunked_prefill_size=4)
        mgr._staging_ctx = PrefillStagingContext(
            invariant_counters=StagingInvariantCounters()
        )
        return mgr

    def _make_payload_peer(self, staging):
        return SimpleNamespace(
            agent_name="decode_agent",
            decode_tp_size=1,
            dst_kv_item_lens=[128],
            dst_kv_mem_kinds=["VRAM"],
            staging=staging,
        )

    def test_staging_hetero_peer_skips_direct_slice_prepared_dlist(self):
        mgr = self._make_manager()
        mgr.enable_staging = True
        mgr.src_mem_kind = "VRAM"
        mgr.kv_args.kv_item_lens = [128]
        mgr._init_hetero_tp_prep_handle = MagicMock()
        peer = self._make_payload_peer(
            SimpleNamespace(base_ptr=0x8000, total_size=4096)
        )

        mgr._prepare_payload_xfer(peer)

        mgr._init_hetero_tp_prep_handle.assert_not_called()

    def test_hetero_peer_without_negotiated_staging_keeps_direct_slice_prep(self):
        for enable_staging, staging in (
            (False, SimpleNamespace(base_ptr=0x8000, total_size=4096)),
            (True, None),
        ):
            with self.subTest(
                enable_staging=enable_staging, remote_staging=staging is not None
            ):
                mgr = self._make_manager()
                mgr.enable_staging = enable_staging
                mgr.src_mem_kind = "VRAM"
                mgr.kv_args.kv_item_lens = [128]
                mgr._init_hetero_tp_prep_handle = MagicMock()
                peer = self._make_payload_peer(staging)

                mgr._prepare_payload_xfer(peer)

                mgr._init_hetero_tp_prep_handle.assert_called_once_with(
                    peer.agent_name,
                    peer,
                    src_mem_kind="VRAM",
                    dst_mem_kind="VRAM",
                )

    def test_cancel_pending_xfers_returns_only_handles_that_remain_active(self):
        agent = MagicMock()
        released = set()

        def check_state(handle):
            if handle == "done" or handle in released:
                return "DONE"
            return "PROC"

        def release(handle):
            if handle == "active":
                raise RuntimeError("backend cannot cancel")
            released.add(handle)

        agent.check_xfer_state.side_effect = check_state
        agent.release_xfer_handle.side_effect = release
        mgr = self._make_manager(agent)

        uncancelled = mgr._cancel_pending_xfers(
            ["done", "cancelled", "active"], room=17
        )

        self.assertEqual(uncancelled, ["active"])
        # DONE handles are released too (their backend state would leak
        # otherwise); only the ones that stay active are reported back.
        self.assertEqual(
            agent.release_xfer_handle.call_args_list,
            [
                unittest.mock.call("done"),
                unittest.mock.call("cancelled"),
                unittest.mock.call("active"),
            ],
        )

    def test_transport_deadline_fails_request_without_fail_stop(self):
        # The UCX plugin reports an exhausted GRANT/ACK retransmit budget as
        # NIXL_ERR_CANCELED (not REMOTE_DISCONNECT, which would make the agent
        # drop the peer's metadata); SGLang no longer keeps its own 45 s clock.
        agent = MagicMock()
        agent.check_xfer_state.side_effect = [
            "PROC",
            RuntimeError("getXferStatus: NIXL_ERR_CANCELED"),
        ]
        mgr = self._make_manager(agent)
        mgr._request_fatal_transfer_shutdown = MagicMock()

        with self.assertRaisesRegex(
            StagingTransferCancelledError, "STAGING_TRANSPORT_DEADLINE"
        ):
            mgr._wait_for_xfers(["handle"], 17, 0, False, staging_transfer=True)

        mgr._request_fatal_transfer_shutdown.assert_not_called()
        # The terminal handle is released, not leaked.
        agent.release_xfer_handle.assert_called_once_with("handle")

    def test_peer_gone_releases_the_raising_handle(self):
        agent = MagicMock()
        agent.check_xfer_state.side_effect = RuntimeError(
            "getXferStatus: NIXL_ERR_REMOTE_DISCONNECT"
        )
        mgr = self._make_manager(agent)
        mgr._request_fatal_transfer_shutdown = MagicMock()

        with self.assertRaisesRegex(StagingTransferCancelledError, "STAGING_PEER_GONE"):
            mgr._wait_for_xfers(["handle"], 17, 0, False)

        agent.release_xfer_handle.assert_called_once_with("handle")
        mgr._request_fatal_transfer_shutdown.assert_not_called()

    def test_backend_error_requests_process_tree_shutdown(self):
        agent = MagicMock()
        agent.check_xfer_state.side_effect = RuntimeError(
            "getXferStatus: NIXL_ERR_BACKEND"
        )
        mgr = self._make_manager(agent)
        mgr._request_fatal_transfer_shutdown = MagicMock()

        with self.assertRaisesRegex(RuntimeError, "NIXL_ERR_BACKEND"):
            mgr._wait_for_xfers(["handle"], 17, 0, False, staging_transfer=True)

        mgr._request_fatal_transfer_shutdown.assert_called_once_with(
            17, 1, reason="staging-terminal-error"
        )

    def test_terminal_nonstaging_xfer_remains_request_scoped(self):
        agent = MagicMock()
        agent.check_xfer_state.return_value = "ERR"
        mgr = self._make_manager(agent)
        mgr._request_fatal_transfer_shutdown = MagicMock()

        with self.assertRaisesRegex(
            StagingTransferCancelledError, "STAGING_HANDLE_ERR"
        ):
            mgr._wait_for_xfers(["handle"], 17, 0, False)

        mgr._request_fatal_transfer_shutdown.assert_not_called()

    def test_terminal_staging_xfer_remains_request_scoped(self):
        agent = MagicMock()
        agent.check_xfer_state.return_value = "ERR"
        mgr = self._make_manager(agent)
        mgr._request_fatal_transfer_shutdown = MagicMock()

        with self.assertRaisesRegex(
            StagingTransferCancelledError, "STAGING_HANDLE_ERR"
        ):
            mgr._wait_for_xfers(["handle"], 17, 0, False, staging_transfer=True)

        mgr._request_fatal_transfer_shutdown.assert_not_called()

    def test_peer_gone_fails_room_without_process_tree_shutdown(self):
        for error_code in ("NIXL_ERR_REMOTE_DISCONNECT", "NIXL_ERR_NOT_FOUND"):
            with self.subTest(error_code=error_code):
                agent = MagicMock()
                agent.check_xfer_state.side_effect = RuntimeError(
                    f"transport failed: {error_code}"
                )
                mgr = self._make_manager(agent)
                mgr._request_fatal_transfer_shutdown = MagicMock()
                mgr._staging_ctx.send_ops[(17, 3, "decode")] = {
                    "state": "POSTED",
                    "handle": "handle",
                }

                with self.assertRaisesRegex(
                    StagingTransferCancelledError, "STAGING_PEER_GONE"
                ):
                    mgr._wait_for_xfers(["handle"], 17, 0, False)
                mgr._mark_staging_send_failed(17, 3, "decode")

                mgr._request_fatal_transfer_shutdown.assert_not_called()
                # The terminal handle is released so its backend state does
                # not leak; the peer being gone makes that a no-op remotely.
                agent.release_xfer_handle.assert_called_once_with("handle")
                self.assertEqual(
                    mgr._staging_ctx.send_ops[(17, 3, "decode")]["state"],
                    "FAILED",
                )

    def test_unknown_xfer_error_still_requests_process_tree_shutdown(self):
        agent = MagicMock()
        agent.check_xfer_state.side_effect = RuntimeError("unclassified failure")
        mgr = self._make_manager(agent)
        mgr._request_fatal_transfer_shutdown = MagicMock()

        with self.assertRaisesRegex(RuntimeError, "unclassified failure"):
            mgr._wait_for_xfers(["handle"], 17, 0, False)

        mgr._request_fatal_transfer_shutdown.assert_called_once_with(
            17, 1, reason="staging-transfer-state-unknown"
        )

    def test_multi_handle_remote_disconnect_uses_worst_attribution(self):
        agent = MagicMock()
        agent.check_xfer_state.side_effect = [
            RuntimeError("NIXL_ERR_REMOTE_DISCONNECT"),
            RuntimeError("unclassified second-handle failure"),
        ]
        mgr = self._make_manager(agent)
        mgr._request_fatal_transfer_shutdown = MagicMock()

        with self.assertRaisesRegex(RuntimeError, "other transfers remain unsafe"):
            mgr._wait_for_xfers(["peer-gone", "unknown"], 17, 0, False)

        mgr._request_fatal_transfer_shutdown.assert_called_once_with(
            17, 1, reason="staging-transfer-state-unknown"
        )

    def test_cancelled_staging_send_is_marked_failed(self):
        mgr = self._make_manager()
        mgr._staging_ctx.send_ops[(17, 3, "decode")] = {
            "state": "POSTED",
            "handle": "handle",
        }

        mgr._mark_staging_send_failed(17, 3, "decode")

        self.assertEqual(
            mgr._staging_ctx.send_ops[(17, 3, "decode")]["state"], "FAILED"
        )

    def test_uncancelled_xfer_requests_process_tree_shutdown(self):
        with (
            patch("sglang.srt.disaggregation.nixl.conn.os.getppid", return_value=321),
            patch("sglang.srt.disaggregation.nixl.conn.os.kill") as kill,
        ):
            NixlKVManager._request_fatal_transfer_shutdown(17, 2)

        kill.assert_called_once_with(321, signal.SIGQUIT)

    def test_register_buffer_to_engine_groups_kv_memory_kinds_in_one_pass(self):
        agent = StagingFakeAgent(register_result=["desc"])
        mgr = self._make_manager(agent)
        mgr.kv_args.kv_data_ptrs = [0x1000, 0x2000, 0x3000]
        mgr.kv_args.kv_data_lens = [64, 128, 256]
        mgr.kv_args.kv_data_mem_kinds = ["VRAM", "DRAM", "VRAM"]
        mgr.kv_args.aux_data_ptrs = [0x4000]
        mgr.kv_args.aux_data_lens = [32]
        mgr.kv_args.state_data_ptrs = []
        mgr.kv_args.state_data_lens = []

        mgr.register_buffer_to_engine()

        self.assertEqual(
            agent.register_memory_calls,
            [
                (
                    [(0x1000, 64, 1, ""), (0x3000, 256, 1, "")],
                    "VRAM",
                ),
                ([(0x2000, 128, 0, "")], "DRAM"),
                ([(0x4000, 32, 0, "")], "DRAM"),
            ],
        )
        self.assertEqual(mgr.kv_descs, [["desc"], ["desc"]])
        self.assertEqual(mgr.aux_descs, ["desc"])

    def test_register_staging_memory_uses_vram_and_fails_on_empty_descs(self):
        agent = StagingFakeAgent(register_result=["staging"])
        mgr = self._make_manager(agent)

        mgr._register_staging_memory(0x1000, 4096, 3)

        self.assertEqual(
            agent.register_memory_calls,
            [([(0x1000, 4096, 3, "")], "VRAM")],
        )

        mgr = self._make_manager(StagingFakeAgent(register_result=[]))
        with self.assertRaisesRegex(RuntimeError, "staging buffer"):
            mgr._register_staging_memory(0x1000, 4096, 3)

    def test_prefetch_staging_reqs_noops_when_disabled_or_missing_kv_buffers(self):
        mgr = self._make_manager()
        mgr.enable_staging = False
        mgr.kv_buffer_tensors = {"k_buffers": [], "v_buffers": [], "page_size": 1}

        mgr._prefetch_staging_reqs(3)

        mgr.enable_staging = True
        mgr.kv_buffer_tensors = None
        mgr._prefetch_staging_reqs(3)

    def test_prefetch_staging_reqs_marks_room_when_no_peer_needs_staging(self):
        mgr = self._make_manager()
        mgr.enable_staging = True
        mgr.kv_buffer_tensors = {"k_buffers": [], "v_buffers": [], "page_size": 1}
        mgr._staging_ctx = PrefillStagingContext()
        mgr.transfer_infos = {
            3: {
                "agent": TransferInfo(
                    room=3,
                    endpoint="127.0.0.1",
                    dst_port=1000,
                    agent_name="agent",
                    dst_kv_indices=np.array([1], dtype=np.int32),
                    dst_aux_index=0,
                    required_dst_info_num=1,
                    dst_state_indices=[],
                )
            }
        }
        mgr.decode_kv_args_table = {
            "agent": SimpleNamespace(decode_tp_size=2),
        }

        mgr._prefetch_staging_reqs(3)

        self.assertIn(3, mgr._staging_ctx.prefetched_rooms)

    def test_do_staging_transfer_requeues_when_allocation_not_ready(self):
        mgr = self._make_manager()
        strategy = MagicMock()
        strategy.check_ready.return_value = (False, 0, -1, 0, -1)
        kv_chunk = TransferKVChunk(
            room=3,
            prefill_kv_indices=np.array([10, 11], dtype=np.int32),
            index_slice=slice(0, 2),
            is_last_chunk=False,
            chunk_id=0,
            prefill_aux_index=None,
            state_indices=None,
        )
        req = SimpleNamespace(room=3, agent_name="decode_agent")
        queue = FakeQueue()

        with patch.dict(
            sys.modules,
            {
                "sglang.srt.disaggregation.common.staging_buffer": (
                    _fake_staging_buffer_module()
                )
            },
        ):
            handle, deferred, handled = mgr._do_staging_transfer(
                strategy,
                kv_chunk,
                kv_chunk.prefill_kv_indices,
                req,
                SimpleNamespace(),
                queue,
            )

        self.assertIsNone(handle)
        self.assertTrue(deferred)
        self.assertFalse(handled)
        self.assertEqual(queue.items, [kv_chunk])

    def test_do_staging_transfer_raises_for_oversized_allocation(self):
        mgr = self._make_manager()
        strategy = MagicMock()
        strategy.check_ready.return_value = (
            False,
            0,
            FakeStagingAllocator.ALLOC_OVERSIZED,
            0,
            -1,
        )
        kv_chunk = TransferKVChunk(
            room=3,
            prefill_kv_indices=np.array([10], dtype=np.int32),
            index_slice=slice(0, 1),
            is_last_chunk=False,
            chunk_id=0,
            prefill_aux_index=None,
            state_indices=None,
        )

        with self.assertRaisesRegex(RuntimeError, "ring buffer total size"):
            with patch.dict(
                sys.modules,
                {
                    "sglang.srt.disaggregation.common.staging_buffer": (
                        _fake_staging_buffer_module()
                    )
                },
            ):
                mgr._do_staging_transfer(
                    strategy,
                    kv_chunk,
                    kv_chunk.prefill_kv_indices,
                    SimpleNamespace(room=3, agent_name="decode_agent"),
                    SimpleNamespace(),
                    FakeQueue(),
                )

    def test_do_staging_transfer_builds_staging_notification(self):
        mgr = self._make_manager()
        strategy = MagicMock()
        strategy.check_ready.return_value = (True, 2, 128, 0, 512)
        strategy.staging_buffer = FakeStagingBuffer()
        kv_chunk = TransferKVChunk(
            room=3,
            prefill_kv_indices=np.array([10, 11], dtype=np.int32),
            index_slice=slice(4, 6),
            is_last_chunk=True,
            chunk_id=7,
            prefill_aux_index=0,
            state_indices=None,
        )
        dst_info = KVArgsRegisterInfo(
            room="None",
            endpoint="127.0.0.1",
            dst_port=1000,
            agent_name="decode_agent",
            agent_metadata=b"",
            dst_kv_ptrs=[],
            dst_kv_mem_kinds=[],
            dst_aux_ptrs=[],
            dst_state_data_ptrs=[],
            gpu_id=5,
            decode_tp_size=1,
            decode_tp_rank=0,
            dst_kv_item_len=128,
            dst_kv_item_lens=[],
            staging=SimpleNamespace(base_ptr=0x8000, total_size=4096),
        )
        calls = []
        mgr.send_kvcache_staged = (
            lambda *args, **kwargs: calls.append((args, kwargs)) or "handle"
        )

        handle, deferred, handled = mgr._do_staging_transfer(
            strategy,
            kv_chunk,
            kv_chunk.prefill_kv_indices,
            SimpleNamespace(room=3, agent_name="decode_agent"),
            dst_info,
            FakeQueue(),
        )

        self.assertEqual(handle, "handle")
        self.assertFalse(deferred)
        self.assertTrue(handled)
        self.assertEqual(calls[0][0][8], "3_stg_7_1_1_2_4_2_decode_agent")

    def test_send_kvcache_staged_uses_one_bulk_vram_write(self):
        mock_gather = MagicMock()
        agent = StagingFakeAgent()
        mgr = self._make_manager(agent)
        mgr.kv_buffer_tensors = {
            "k_buffers": [FakeTensor(), FakeTensor()],
            "v_buffers": [FakeTensor(), FakeTensor()],
            "page_size": 2,
        }

        with patch.dict(
            sys.modules,
            {
                "sglang.srt.disaggregation.common.staging_buffer": (
                    _fake_staging_buffer_module(mock_gather)
                )
            },
        ):
            handle = mgr.send_kvcache_staged(
                "peer",
                np.array([1, 2], dtype=np.int32),
                dst_staging_ptr=0x100000,
                dst_staging_size=1 << 20,
                dst_gpu_id=4,
                dst_tp_rank=0,
                dst_attn_tp_size=1,
                dst_kv_item_len=128,
                notif="3_stg_0_1_1_0_0_2_decode_agent",
                staging_buffer=FakeStagingBuffer(ptr=0x9000, size=1 << 20),
            )

        self.assertEqual(handle, "handle")
        mock_gather.assert_called_once()
        src_reqs, src_mem = agent.get_xfer_descs_calls[0]
        dst_reqs, dst_mem = agent.get_xfer_descs_calls[1]
        self.assertEqual(src_mem, "VRAM")
        self.assertEqual(dst_mem, "VRAM")
        self.assertEqual(src_reqs.shape, (1, 3))
        self.assertEqual(dst_reqs.shape, (1, 3))
        self.assertTrue(np.issubdtype(src_reqs.dtype, np.integer))
        self.assertTrue(np.issubdtype(dst_reqs.dtype, np.integer))
        self.assertEqual(int(src_reqs[0, 0]), 0x9000)
        self.assertGreaterEqual(int(dst_reqs[0, 0]), 0x100000)
        self.assertEqual(agent.initialize_xfer_calls[0][0], "WRITE")
        self.assertEqual(
            agent.initialize_xfer_calls[0][-1],
            b"3_stg_0_1_1_0_0_2_decode_agent",
        )

    def test_partial_staging_write_targets_each_full_layout_layer_interval(self):
        agent = StagingFakeAgent()
        mgr = self._make_manager(agent)
        mgr.kv_buffer_tensors = {
            "k_buffers": [FakeTensor(), FakeTensor()],
            "v_buffers": [FakeTensor(), FakeTensor()],
            "page_size": 2,
        }

        with patch.dict(
            sys.modules,
            {
                "sglang.srt.disaggregation.common.staging_buffer": (
                    _fake_staging_buffer_module()
                )
            },
        ):
            handle = mgr.send_kvcache_staged(
                "peer",
                np.array([3, 4], dtype=np.int32),
                dst_staging_ptr=0x100000,
                dst_staging_size=1 << 20,
                dst_gpu_id=4,
                dst_tp_rank=0,
                dst_attn_tp_size=1,
                dst_kv_item_len=128,
                notif="notif",
                staging_buffer=FakeStagingBuffer(ptr=0x9000, size=1 << 20),
                staging_page_offset=2,
                staging_allocation_size=1024,
            )

        self.assertEqual(handle, "handle")
        src_reqs = agent.get_xfer_descs_calls[0][0]
        dst_reqs = agent.get_xfer_descs_calls[1][0]
        self.assertEqual(src_reqs.shape, (4, 3))
        self.assertEqual(dst_reqs.shape, (4, 3))
        np.testing.assert_array_equal(src_reqs[:, 1], [64, 64, 64, 64])
        np.testing.assert_array_equal(
            dst_reqs[:, 0],
            [0x100240, 0x1002C0, 0x100340, 0x1003C0],
        )

    def test_send_kvcache_staged_falls_back_when_prefill_buffer_too_small(self):
        mgr = self._make_manager()
        mgr.kv_buffer_tensors = {
            "k_buffers": [FakeTensor(), FakeTensor()],
            "v_buffers": [FakeTensor(), FakeTensor()],
            "page_size": 2,
        }

        with patch.dict(
            sys.modules,
            {
                "sglang.srt.disaggregation.common.staging_buffer": (
                    _fake_staging_buffer_module()
                )
            },
        ):
            handle = mgr.send_kvcache_staged(
                "peer",
                np.array([1, 2], dtype=np.int32),
                dst_staging_ptr=0xA000,
                dst_staging_size=1 << 20,
                dst_gpu_id=4,
                dst_tp_rank=0,
                dst_attn_tp_size=1,
                dst_kv_item_len=128,
                notif="notif",
                staging_buffer=FakeStagingBuffer(size=1),
            )

        self.assertIsNone(handle)


class TestDecodeStagingStallGuard(CustomTestCase):
    @staticmethod
    def _make_handler_and_request():
        receiver = SimpleNamespace(chunk_staging_infos=[(41, 0, 1, 0, 1)])
        event = MagicMock()
        decode_req = SimpleNamespace(
            req=SimpleNamespace(bootstrap_room=17),
            kv_receiver=receiver,
        )
        allocator = MagicMock()
        allocator.invariant_counters = StagingInvariantCounters()
        allocator.get_watermark.return_value = (3, 8)
        with patch("sglang.srt.disaggregation.common.staging_handler.threading.Thread"):
            handler = DecodeStagingHandler(
                kv_manager=MagicMock(),
                staging_allocator=allocator,
                kv_buffer_info={},
                decode_tp=1,
                total_kv_heads=1,
                tp_rank=0,
                scheduler=MagicMock(),
            )
        handler.register_decode_req(17, decode_req)
        decode_req._staging_data_started = True
        decode_req._chunk_events = [(event, 41, 0)]
        decode_req._staging_all_success = True
        decode_req._staging_stall_since = 0.0
        handler._room_lifecycles[17].chunk_states[0] = "SCATTER_SUBMITTED"
        handler._free_allocation = MagicMock()
        return handler, receiver, decode_req, event

    def test_completed_last_scatter_is_consumed_before_stall_check(self):
        handler, receiver, decode_req, event = self._make_handler_and_request()
        event.query.return_value = True

        with patch(
            "sglang.srt.disaggregation.common.staging_handler.time.monotonic",
            return_value=1000.0,
        ):
            handler.advance_scatter(decode_req)

        self.assertFalse(decode_req._staging_stall_failed)
        self.assertTrue(decode_req._staging_scatter_done)
        self.assertEqual(decode_req._chunk_events, [])
        self.assertEqual(receiver.chunk_staging_infos[-1], (-1, -1, 0, -1, 0))
        handler._free_allocation.assert_called_once_with(41, decode_req)
        handler.kv_manager.record_failure.assert_not_called()

    def test_allocation_only_does_not_start_staging_stall(self):
        handler, _receiver, decode_req, _event = self._make_handler_and_request()
        decode_req._staging_data_started = False
        decode_req._chunk_events = []
        decode_req._staging_stall_since = 0.0

        with patch(
            "sglang.srt.disaggregation.common.staging_handler.time.monotonic",
            return_value=1000.0,
        ):
            handler._check_room_stall(17, decode_req)

        self.assertFalse(decode_req._staging_stall_failed)
        self.assertIsNone(decode_req._staging_stall_since)
        handler.kv_manager.record_failure.assert_not_called()

    def test_started_writer_without_followup_progress_still_stalls(self):
        handler, _receiver, decode_req, _event = self._make_handler_and_request()
        decode_req._chunk_events = []
        decode_req._staging_stall_since = 0.0

        with patch(
            "sglang.srt.disaggregation.common.staging_handler.time.monotonic",
            return_value=1000.0,
        ):
            handler._check_room_stall(17, decode_req)

        self.assertTrue(decode_req._staging_stall_failed)
        handler.kv_manager.record_failure.assert_called_once()

    def test_late_progress_cannot_revive_a_failed_room(self):
        handler, _receiver, decode_req, event = self._make_handler_and_request()
        event.query.return_value = False

        with patch(
            "sglang.srt.disaggregation.common.staging_handler.time.monotonic",
            return_value=1000.0,
        ):
            handler._check_room_stall(17, decode_req)

        self.assertTrue(decode_req._staging_stall_failed)
        handler._note_staging_progress(decode_req)
        self.assertEqual(decode_req._staging_stall_since, 0.0)


if __name__ == "__main__":
    unittest.main()
