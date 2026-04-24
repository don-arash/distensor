"""Pipeline-parallel forward + backward parity on a tiny transformer.

Two-stage pipeline: stage 0 owns the first transformer block, stage 1
owns the second block plus the final norm and head. Activations cross
the boundary via ``PPTransferBuffer`` (the same simulation-mode buffer
``PPTransferExecutor`` uses when no P2P manager is configured), and the
boundary tensor is detached + re-attached to mirror the cross-worker
autograd break — each stage owns its own autograd graph, and gradients
flow across the boundary only through the explicit gradient transfer.

Reference path: single-device run of the same model on the same input,
same loss ``sum(y**2)``. Post-backward, every parameter's gradient on
the pipeline path must match the reference's gradient on the same named
parameter — no tolerance slop needed since the boundary detach introduces
no numerical noise.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.sync.pp_transfer import PPTransferBuffer
from distensor.testing import GoldenModels, assert_parity, golden_input


def _split_transformer(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return (stage0, stage1) views of ``model`` sharing its parameters.

    Stage 0 holds block 0; stage 1 holds block 1 plus norm + head. The
    split relies on the known two-block topology of ``tiny_transformer``.
    """

    class _Stage0(nn.Module):
        def __init__(self, parent: nn.Module) -> None:
            super().__init__()
            self.block = parent.blocks[0]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    class _Stage1(nn.Module):
        def __init__(self, parent: nn.Module) -> None:
            super().__init__()
            self.block = parent.blocks[1]
            self.norm = parent.norm
            self.head = parent.head

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.norm(self.block(x)))

    return _Stage0(model), _Stage1(model)


class PPParityTest(absltest.TestCase):
    def test_two_stage_forward_backward(self) -> None:
        # Reference path — single device, same weights, same batch.
        ref_model = GoldenModels.tiny_transformer(dim=16, layers=2, heads=2)
        x = golden_input((2, 4, 16))
        ref_out = ref_model(x)
        ref_out.pow(2).sum().backward()
        ref_grads = {
            name: p.grad.detach().clone()
            for name, p in ref_model.named_parameters()
        }
        ref_out = ref_out.detach().clone()

        # Pipeline path — two stages, boundary detach + PPTransferBuffer.
        pp_model = GoldenModels.tiny_transformer(dim=16, layers=2, heads=2)
        stage0, stage1 = _split_transformer(pp_model)
        buf = PPTransferBuffer(capacity=4)

        # --- Stage 0 forward. Retain a reference so backward reattaches.
        act0 = stage0(x)
        buf.store_activation(micro_batch_id=0, activation=act0)

        # --- Cross-worker boundary: stage 1 "receives" a detached copy.
        received = buf.get_activation(0)
        assert received is not None
        boundary = received.detach().requires_grad_(True)

        # --- Stage 1 forward + loss + backward.
        y = stage1(boundary)
        y.pow(2).sum().backward()

        # Assert stage-1 view of the output matches the reference.
        assert_parity(y.detach(), ref_out, name="pp_stage1_out")

        # --- Cross-worker gradient transfer (stage 1 → stage 0).
        assert boundary.grad is not None
        buf.store_gradient(micro_batch_id=0, gradient=boundary.grad.detach().clone())
        grad_to_stage0 = buf.pop_gradient(0)
        assert grad_to_stage0 is not None

        # --- Stage 0 backward using the gradient received from stage 1.
        act0.backward(grad_to_stage0)

        # Every parameter's grad must match the single-device reference.
        for name, p in pp_model.named_parameters():
            self.assertIsNotNone(p.grad, f"no grad for {name} on pp path")
            assert_parity(p.grad, ref_grads[name], name=f"pp_grad_{name}")

    def test_buffer_capacity_evicts_oldest(self) -> None:
        """PPTransferBuffer silently drops the oldest entry once full."""
        buf = PPTransferBuffer(capacity=2)
        t0 = torch.zeros(4)
        t1 = torch.ones(4)
        t2 = torch.ones(4) * 2
        buf.store_activation(0, t0)
        buf.store_activation(1, t1)
        buf.store_activation(2, t2)  # evicts mb=0
        self.assertIsNone(buf.get_activation(0))
        self.assertTrue(torch.equal(buf.get_activation(1), t1))
        self.assertTrue(torch.equal(buf.get_activation(2), t2))


if __name__ == "__main__":
    absltest.main()
