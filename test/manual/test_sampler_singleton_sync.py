"""CPU-only regression checks for sampler token synchronization.

Execute the actual method extracted from sampler.py without importing CUDA-only
sampling dependencies. The distributed backend is mocked; these checks do not
replace an end-to-end GPU test of grammar decoding and PD transfer.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


SAMPLER_PATH = (
    Path(__file__).resolve().parents[2] / "python/sglang/srt/layers/sampler.py"
)


def load_sync_method(distributed, force_sync):
    tree = ast.parse(SAMPLER_PATH.read_text())
    sampler = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "Sampler"
    )
    method = next(
        node
        for node in sampler.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_sync_token_ids_across_tp"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            method,
        ],
        type_ignores=[],
    )
    namespace = {
        "torch": SimpleNamespace(distributed=distributed),
        "dist": distributed,
        "SYNC_TOKEN_IDS_ACROSS_TP": force_sync,
    }
    exec(compile(ast.fix_missing_locations(module), str(SAMPLER_PATH), "exec"), namespace)
    return namespace[method.name]


class TestSamplerSingletonSync(unittest.TestCase):
    def setUp(self):
        self.singleton_group = object()
        self.multi_group = object()
        self.distributed = SimpleNamespace(
            ReduceOp=SimpleNamespace(MIN=object()),
            get_world_size=Mock(side_effect=self.group_size),
            all_reduce=Mock(side_effect=self.reduce),
        )

    def group_size(self, *, group):
        # Require the selected sync group, not the global/default world size.
        if group is self.singleton_group:
            return 1
        if group is self.multi_group:
            return 2
        raise RuntimeError("invalid process group")

    def reduce(self, tokens, *, op, group):
        if group is self.singleton_group:
            raise RuntimeError("singleton NCCL initialization: CUDA out of memory")
        self.assertIs(group, self.multi_group)
        self.assertIs(op, self.distributed.ReduceOp.MIN)
        # Simulate another rank proposing a smaller token ID.
        tokens[0] = min(tokens[0], 3)

    def run_sync(self, group, *, grammar, force_sync):
        method = load_sync_method(self.distributed, force_sync)
        tokens = [7]
        method(
            SimpleNamespace(tp_sync_group=group),
            tokens,
            SimpleNamespace(grammars=[object()] if grammar else None),
        )
        return tokens

    def test_singleton_grammar_avoids_nccl_allocation(self):
        self.assertEqual(
            self.run_sync(self.singleton_group, grammar=True, force_sync=False), [7]
        )
        self.distributed.all_reduce.assert_not_called()

    def test_singleton_forced_sync_avoids_nccl_allocation(self):
        self.assertEqual(
            self.run_sync(self.singleton_group, grammar=False, force_sync=True), [7]
        )
        self.distributed.all_reduce.assert_not_called()

    def test_multi_rank_preserves_min_for_both_triggers(self):
        for grammar, force_sync in [(True, False), (False, True)]:
            with self.subTest(grammar=grammar, force_sync=force_sync):
                self.assertEqual(
                    self.run_sync(
                        self.multi_group, grammar=grammar, force_sync=force_sync
                    ),
                    [3],
                )
        self.assertEqual(self.distributed.all_reduce.call_count, 2)

    def test_ordinary_request_needs_no_distributed_call(self):
        self.assertEqual(
            self.run_sync(self.multi_group, grammar=False, force_sync=False), [7]
        )
        self.distributed.get_world_size.assert_not_called()
        self.distributed.all_reduce.assert_not_called()

    def test_singleton_skip_does_not_disable_other_groups(self):
        self.run_sync(self.singleton_group, grammar=True, force_sync=False)
        self.assertEqual(
            self.run_sync(self.multi_group, grammar=True, force_sync=False), [3]
        )
        self.distributed.all_reduce.assert_called_once()

    def test_group_lookup_error_is_not_silenced(self):
        with self.assertRaisesRegex(RuntimeError, "invalid process group"):
            self.run_sync(object(), grammar=True, force_sync=False)


if __name__ == "__main__":
    unittest.main()
