Loss Functions
==============

Configure and customize loss functions for distributed training.

.. seealso::

   Module reference: :doc:`/modules/training`

LossConfig
----------

Loss is computed on the last pipeline stage. Configure via ``LossConfig``:

.. code-block:: python

   from distensor.training import LossConfig

   # Default CrossEntropyLoss
   loss_config = LossConfig()

   # With options
   loss_config = LossConfig(
       loss_type="cross_entropy",
       label_smoothing=0.1,
       class_weights=[1.0, 2.0, 0.5],
       ignore_index=-100,
   )

   # Use in train step
   result = trainer.train_step(batch, labels, loss_config=loss_config)

Built-in Loss Types
-------------------

.. list-table::
   :header-rows: 1

   * - Type
     - Description
     - Parameters
   * - ``cross_entropy``
     - ``nn.CrossEntropyLoss`` for classification
     - ``label_smoothing``, ``class_weights``, ``ignore_index``, ``reduction``
   * - ``mse``
     - ``nn.MSELoss`` for regression
     - ``reduction``
   * - ``bce``
     - ``nn.BCEWithLogitsLoss`` for binary classification
     - ``class_weights``, ``reduction``
   * - ``nll``
     - ``nn.NLLLoss`` (negative log likelihood)
     - ``class_weights``, ``ignore_index``, ``reduction``
   * - ``huber``
     - ``nn.HuberLoss`` (robust regression)
     - ``reduction``, ``delta`` (via ``custom_params``)
   * - ``custom``
     - User-supplied callable via ``custom_fn`` (local only, not serializable)
     -

Custom Loss Functions
---------------------

Register custom losses that serialize to workers:

.. code-block:: python

   from distensor.training import register_loss, LossConfig
   import torch.nn as nn
   import torch.nn.functional as F

   @register_loss("focal")
   class FocalLoss(nn.Module):
       """Focal loss for class imbalance."""

       def __init__(self, gamma=2.0, alpha=None, **kwargs):
           super().__init__()
           self.gamma = gamma
           self.alpha = alpha

       def forward(self, output, target):
           ce = F.cross_entropy(output, target, reduction="none")
           pt = torch.exp(-ce)
           focal = (1 - pt) ** self.gamma * ce

           if self.alpha is not None:
               alpha_t = self.alpha[target]
               focal = alpha_t * focal

           return focal.mean()

   # Use the custom loss
   config = LossConfig(
       loss_type="focal",
       custom_params={"gamma": 2.5, "alpha": [0.25, 0.75]},
   )
   result = trainer.train_step(batch, labels, loss_config=config)

Requirements for Custom Losses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. Must be a ``nn.Module`` subclass
2. Must accept ``**kwargs`` in ``__init__`` (for serialization)
3. ``forward(output, target)`` signature
4. Must be registered before training starts (on all workers)

Loss at Last Stage
------------------

Loss is always computed at the last pipeline stage. The ``LabelDistributor``
streams labels to last-stage workers:

.. code-block:: text

   Driver                    Last Stage Workers
     │                              │
     ├─── Labels ────────────────────►│ Compute loss
     │                              │ loss.backward()
     │◄─── Loss value ──────────────┤

The loss value is replicated across all TP ranks at the last stage, ensuring
consistent backward pass.

See Also
--------

- :doc:`training-loop` - Training step API
- :doc:`/architecture/training-stack/training-module` - Loss distribution internals
