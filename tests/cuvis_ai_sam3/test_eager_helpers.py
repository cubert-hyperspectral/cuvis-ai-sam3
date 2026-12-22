"""The helpers that used to be TorchScript keep their results as plain functions.

torch 2.16 has no ``torch.jit.script``. The vendored box, loss and image helpers run eagerly
on every torch version; each test compares one of them with an independent definition.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torchvision.transforms.functional import normalize, resize, to_tensor

from sam3.model import box_ops
from sam3.model.utils.sam1_utils import SAM2Transforms


def _boxes() -> tuple[torch.Tensor, torch.Tensor]:
    """Three pairs of xyxy boxes: overlapping, one inside the other, apart."""
    first = torch.tensor([[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 8.0, 8.0], [0.0, 0.0, 2.0, 2.0]])
    second = torch.tensor([[2.0, 2.0, 6.0, 6.0], [2.0, 2.0, 4.0, 4.0], [5.0, 5.0, 7.0, 9.0]])
    return first, second


def test_fast_diag_box_iou_is_the_diagonal_of_box_iou() -> None:
    """Pairwise IoU of row i with row i, the value the tracker matches boxes with."""
    first, second = _boxes()
    iou = box_ops.fast_diag_box_iou(first, second)
    torch.testing.assert_close(iou, box_ops.box_iou(first, second)[0].diagonal())
    torch.testing.assert_close(iou, torch.tensor([4 / 28, 4 / 64, 0.0]))


def test_fast_diag_generalized_box_iou_is_the_diagonal_of_generalized_box_iou() -> None:
    """Pairwise generalized IoU, negative for boxes that lie apart."""
    first, second = _boxes()
    giou = box_ops.fast_diag_generalized_box_iou(first, second)
    torch.testing.assert_close(giou, box_ops.generalized_box_iou(first, second).diagonal())
    assert giou[2] < 0


def test_contrastive_align_matches_the_hand_computed_loss() -> None:
    """One box, two tokens, the first one positive."""
    from sam3.train.loss.loss_fns import _contrastive_align

    logits = torch.tensor([[[2.0, 0.0]]])
    positive_map = torch.tensor([[[True, False]]])
    box_to_token = -2.0 + np.log(np.exp(2.0) + np.exp(0.0))
    token_to_box = -2.0 + 2.0  # the only box of the only positive token
    loss = _contrastive_align(logits, positive_map)
    assert loss.item() == pytest.approx((box_to_token + token_to_box) / 2, abs=1e-5)


def test_sam2_transforms_resize_and_normalize() -> None:
    """Resize to the model resolution, then scale [0, 1] to [-1, 1]."""
    image = np.random.default_rng(0).integers(0, 256, (12, 20, 3), dtype=np.uint8)
    transforms = SAM2Transforms(resolution=16, mask_threshold=0.0)
    expected = normalize(resize(to_tensor(image), [16, 16]), [0.5] * 3, [0.5] * 3)
    torch.testing.assert_close(transforms(image), expected)
    batch = transforms.forward_batch([image, image])
    assert batch.shape == (2, 3, 16, 16)
    torch.testing.assert_close(batch[1], expected)
