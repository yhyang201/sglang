"""Tests for the shared multimodal feature materialization helper."""

import ctypes
import mmap
import pickle
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.managers.mm_schedule import _move_items_to_device
from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.managers.req_types import Modality, MultimodalDataItem
from sglang.srt.multimodal import mm_utils as mm_utils_mod
from sglang.srt.multimodal.mm_utils import (
    _MADV_POPULATE_READ,
    materialize_multimodal_features,
    populate_host_pages,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestFeatureMaterialization(CustomTestCase):
    def test_packs_variable_length_features_and_converts_dtype(self):
        features = [
            torch.arange(6, dtype=torch.float32).view(2, 3),
            torch.arange(9, dtype=torch.float32).view(3, 3) + 10,
        ]

        result = materialize_multimodal_features(
            features, device=torch.device("cpu"), dtype=torch.bfloat16
        )

        self.assertEqual(result.shape, (5, 3))
        self.assertEqual(result.dtype, torch.bfloat16)
        torch.testing.assert_close(result.float(), torch.cat(features, dim=0))

    def test_rejects_incompatible_trailing_shapes(self):
        with self.assertRaisesRegex(ValueError, "matching trailing shapes"):
            materialize_multimodal_features(
                [torch.empty(2, 3), torch.empty(1, 4)],
                device=torch.device("cpu"),
                dtype=torch.float32,
            )

    def test_populate_host_pages_aligns_range_and_uses_madv_populate_read(self):
        base = torch.arange(4096, dtype=torch.float32)
        tensor = base[3:2051]  # unaligned start pointer, contiguous slice
        fake_libc = MagicMock()
        fake_libc.madvise.return_value = 0

        with (
            patch.object(mm_utils_mod.sys, "platform", "linux"),
            patch.object(mm_utils_mod, "_libc", return_value=fake_libc),
        ):
            populate_host_pages(tensor)

        fake_libc.madvise.assert_called_once()
        start_arg, len_arg, advice_arg = fake_libc.madvise.call_args.args
        page = mmap.PAGESIZE
        ptr = tensor.data_ptr()
        nbytes = tensor.numel() * tensor.element_size()
        self.assertIsInstance(start_arg, ctypes.c_void_p)
        self.assertIsInstance(len_arg, ctypes.c_size_t)
        self.assertEqual(start_arg.value % page, 0)
        self.assertLessEqual(start_arg.value, ptr)
        self.assertEqual(len_arg.value % page, 0)
        self.assertGreaterEqual(start_arg.value + len_arg.value, ptr + nbytes)
        self.assertEqual(advice_arg, _MADV_POPULATE_READ)

    def test_populate_host_pages_ignores_madvise_error(self):
        tensor = torch.ones(128, dtype=torch.bfloat16)
        fake_libc = MagicMock()
        fake_libc.madvise.return_value = -1

        with (
            patch.object(mm_utils_mod.sys, "platform", "linux"),
            patch.object(mm_utils_mod, "_libc", return_value=fake_libc),
        ):
            populate_host_pages(tensor)

        fake_libc.madvise.assert_called_once()

    def test_populate_host_pages_skips_non_applicable_tensors(self):
        fake_libc = MagicMock()
        with (
            patch.object(mm_utils_mod.sys, "platform", "linux"),
            patch.object(mm_utils_mod, "_libc", return_value=fake_libc),
        ):
            # Empty tensor
            populate_host_pages(torch.empty(0, 4, dtype=torch.bfloat16))
            # Non-contiguous tensor
            populate_host_pages(torch.arange(12, dtype=torch.float32).view(3, 4).t())
            # Pinned tensor (mocked)
            pinned_mock = MagicMock(spec=torch.Tensor)
            pinned_mock.is_cpu = True
            pinned_mock.is_contiguous.return_value = True
            pinned_mock.numel.return_value = 16
            pinned_mock.is_pinned.return_value = True
            populate_host_pages(pinned_mock)
            # Non-CPU tensor (mocked)
            cuda_mock = MagicMock(spec=torch.Tensor)
            cuda_mock.is_cpu = False
            populate_host_pages(cuda_mock)

        fake_libc.madvise.assert_not_called()

        # Non-Linux platform
        with (
            patch.object(mm_utils_mod.sys, "platform", "darwin"),
            patch.object(mm_utils_mod, "_libc", return_value=fake_libc),
        ):
            populate_host_pages(torch.ones(64, dtype=torch.bfloat16))

        fake_libc.madvise.assert_not_called()

    def test_materialize_only_populates_for_cuda_destination(self):
        features = [
            torch.arange(6, dtype=torch.bfloat16).view(2, 3),
            torch.arange(9, dtype=torch.bfloat16).view(3, 3),
        ]
        with patch.object(mm_utils_mod, "populate_host_pages") as mock_pop:
            materialize_multimodal_features(
                features, device=torch.device("cpu"), dtype=torch.bfloat16
            )
        mock_pop.assert_not_called()

        if torch.cuda.is_available():
            with patch.object(
                mm_utils_mod, "populate_host_pages", wraps=populate_host_pages
            ) as spy_pop:
                out = materialize_multimodal_features(
                    features, device=torch.device("cuda"), dtype=torch.bfloat16
                )
            self.assertEqual(spy_pop.call_count, 2)
            torch.testing.assert_close(out.cpu(), torch.cat(features, dim=0))

    def test_move_items_to_device_populates_for_cuda_destination(self):
        item = MultimodalDataItem(
            feature=torch.arange(12, dtype=torch.bfloat16).view(4, 3),
            modality=Modality.IMAGE,
        )

        def dummy_embed(_items):
            return None

        with patch(
            "sglang.srt.managers.mm_schedule.populate_host_pages"
        ) as mock_pop:
            _move_items_to_device([item], torch.device("cpu"), dummy_embed)
        mock_pop.assert_not_called()

        if torch.cuda.is_available():
            with patch(
                "sglang.srt.managers.mm_schedule.populate_host_pages",
                wraps=populate_host_pages,
            ) as spy_pop:
                _move_items_to_device([item], torch.device("cuda"), dummy_embed)
            spy_pop.assert_called_once()
            self.assertEqual(item.feature.device.type, "cuda")

    @unittest.skipUnless(sys.platform == "linux", "Linux /dev/shm COW test")
    def test_shm_materialize_populate_preserves_cow_isolation(self):
        src = torch.arange(512 * 1024, dtype=torch.bfloat16).view(512, 1024)
        ptr = ShmPointerMMData(src)
        payload = pickle.dumps(ptr)
        r1 = pickle.loads(payload)
        r2 = pickle.loads(payload)
        t1 = r1.materialize()
        t2 = r2.materialize()

        populate_host_pages(t1)
        populate_host_pages(t2)

        t1[0, 0] = -1.0
        self.assertEqual(t2[0, 0].item(), src[0, 0].item())
        torch.testing.assert_close(t2, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
