"""TP1 bulk staging must be negotiated and retain the scatter completion gate."""

import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVReceiver
from sglang.srt.disaggregation.common.staging_buffer import compute_staging_layout
from sglang.srt.disaggregation.nixl.conn import (
    KVArgsRegisterInfo,
    NixlKVManager,
    NixlKVReceiver,
)
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNixlTP1Staging(unittest.TestCase):
    def manager(self, enabled=True):
        mgr = object.__new__(NixlKVManager)
        mgr.enable_tp1_staging = enabled
        mgr.enable_staging = True
        mgr.attn_tp_size = mgr.attn_cp_size = mgr.pp_size = 1
        mgr.is_mla_backend = mgr.is_hybrid_mla_backend = False
        mgr.kv_args = SimpleNamespace(kv_data_mem_kinds=["VRAM"] * 96)
        return mgr

    def receiver(self, enabled=True, peer=True):
        receiver = object.__new__(NixlKVReceiver)
        receiver.kv_mgr = self.manager(enabled)
        receiver.prefill_info = SimpleNamespace(attn_tp_size=1)
        receiver.bootstrap_infos = [
            {"transfer_capabilities": ["nixl_tp1_staging_v1"]} if peer else {}
        ]
        receiver.conclude_state = None
        receiver.require_staging = False
        return receiver

    def test_both_endpoints_must_opt_in(self):
        for local, peer in [(False, False), (False, True), (True, False), (True, True)]:
            with self.subTest(local=local, peer=peer):
                receiver = self.receiver(local, peer)
                self.assertEqual(receiver._uses_tp1_staging(), local and peer)
                with patch.object(CommonKVReceiver, "init"):
                    receiver.init(0)
                self.assertEqual(receiver.require_staging, local and peer)

    def test_failed_bootstrap_does_not_enable_scatter(self):
        receiver = self.receiver()
        receiver.conclude_state = KVPoll.Failed
        receiver.bootstrap_infos = None
        with patch.object(CommonKVReceiver, "init"):
            receiver.init(0)
        self.assertFalse(receiver.require_staging)

    def test_sender_honors_negotiated_mode_and_preserves_hetero_tp(self):
        mgr = self.manager()
        peer = SimpleNamespace(
            staging=object(), decode_tp_size=1, use_tp1_staging=False
        )
        self.assertFalse(mgr._is_staging_peer(peer))
        peer.use_tp1_staging = True
        self.assertTrue(mgr._is_staging_peer(peer))
        mgr.enable_tp1_staging = False
        self.assertFalse(mgr._is_staging_peer(peer))
        mgr.attn_tp_size = 2
        self.assertTrue(mgr._is_staging_peer(peer))
        peer.staging = None
        self.assertFalse(mgr._is_staging_peer(peer))

    def test_capability_is_limited_to_supported_topology_and_memory(self):
        for attr in ["attn_tp_size", "attn_cp_size", "pp_size"]:
            mgr = self.manager()
            setattr(mgr, attr, 2)
            self.assertEqual(mgr.get_bootstrap_transfer_capabilities(), [])
        for attr in ["is_mla_backend", "is_hybrid_mla_backend"]:
            mgr = self.manager()
            setattr(mgr, attr, True)
            self.assertEqual(mgr.get_bootstrap_transfer_capabilities(), [])
        mgr = self.manager()
        mgr.kv_args.kv_data_mem_kinds = ["DRAM"]
        self.assertEqual(mgr.get_bootstrap_transfer_capabilities(), [])

    def test_capability_before_common_manager_registration_normalizes_memory(self):
        mgr = self.manager()
        del mgr.kv_args.kv_data_mem_kinds
        self.assertEqual(
            mgr.get_bootstrap_transfer_capabilities(), ["nixl_tp1_staging_v1"]
        )

    def test_wire_extension_is_optional(self):
        q = lambda n: struct.pack("Q", n)
        fields = [
            b"None",
            b"127.0.0.1",
            b"1234",
            b"agent",
            b"meta",
            q(1),
            q(2),
            b"",
            b"0",
            b"1",
            b"0",
            b"512",
            b"",
            b"",
            q(3),
            b"4096",
            b"8",
            b"",
            q(512),
        ]
        self.assertFalse(KVArgsRegisterInfo.from_zmq(fields).use_tp1_staging)
        # Frames 19/20 carry the PP layer-ID extension; the flag follows them.
        self.assertFalse(
            KVArgsRegisterInfo.from_zmq(fields + [b"", b""]).use_tp1_staging
        )
        self.assertTrue(
            KVArgsRegisterInfo.from_zmq(fields + [b"", b"", b"1"]).use_tp1_staging
        )

    def test_full_grid_requires_384_mib_not_256_mib(self):
        self.assertEqual(
            compute_staging_layout(1, 1, 0, 4, 8192, 128, 48),
            (1, [384 * 1024**2], 384 * 1024**2),
        )
        mgr = self.manager()
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.server_args = SimpleNamespace(chunked_prefill_size=8192)
        tensors = [torch.empty((0, 4, 128), dtype=torch.uint8)] * 48
        mgr._staging_ctx = SimpleNamespace(
            buffers=[SimpleNamespace(fits=lambda n: n <= 256 * 1024**2)]
        )
        with self.assertRaisesRegex(ValueError, "increase"):
            mgr.set_kv_buffer_tensors(tensors, tensors, 1)
        mgr._staging_ctx.buffers = [SimpleNamespace(fits=lambda n: n <= 512 * 1024**2)]
        mgr.set_kv_buffer_tensors(tensors, tensors, 1)


if __name__ == "__main__":
    unittest.main()
