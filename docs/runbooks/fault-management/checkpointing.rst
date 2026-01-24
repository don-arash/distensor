Checkpointing and Recovery
==========================

Save and restore distributed training state.

Automatic Checkpointing
-----------------------

The trainer automatically coordinates distributed checkpoints:

.. code-block:: python

   from distensor.training import Trainer

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       checkpoint_dir="/path/to/checkpoints",
       checkpoint_every_n_steps=500,
   )

   result = trainer.run(data_loader, epochs=10)

Manual Checkpointing
--------------------

Trigger checkpoints explicitly in your training loop:

.. code-block:: python

   for epoch in range(num_epochs):
       for step, batch in enumerate(data_loader):
           result = trainer.train_step(batch["input_ids"], batch["labels"])

           if step % 500 == 0:
               trainer.save_checkpoint(f"checkpoint-{step}")

Resume from Checkpoint
----------------------

Resume training from a saved checkpoint:

.. code-block:: python

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       resume_from="/path/to/checkpoints/checkpoint-5000",
   )

   # Training resumes from step 5000
   result = trainer.run(data_loader, epochs=10)

Checkpoint Contents
-------------------

Distributed checkpoints include:

- **Model shards**: Each worker's portion of the model
- **Optimizer state**: Per-shard optimizer state (momentum, variance)
- **Training state**: Current step, epoch, RNG states
- **Topology**: Shard-to-worker mapping for validation

Checkpoint Storage
------------------

Checkpoints can be stored locally or in cloud storage:

.. code-block:: python

   # Local filesystem
   trainer = Trainer(..., checkpoint_dir="/local/path")

   # S3 (requires distensor[cloud])
   trainer = Trainer(..., checkpoint_dir="s3://bucket/checkpoints")

   # GCS
   trainer = Trainer(..., checkpoint_dir="gs://bucket/checkpoints")

Failure Recovery
----------------

When a worker fails during training:

1. The hub detects the failure via missed heartbeats
2. Training pauses automatically
3. A replacement worker is allocated (if available)
4. The trainer restores the failed worker's shard from the latest checkpoint
5. Training resumes

Best Practices
--------------

1. **Checkpoint frequency**: Balance between recovery time and storage/overhead.
   Recommended: every 500-1000 steps for large models.

2. **Checkpoint retention**: Keep the last N checkpoints to limit storage.
   The trainer auto-prunes older checkpoints by default.

3. **Async checkpointing**: Checkpointing runs asynchronously to minimize
   training overhead. The trainer ensures consistency.

4. **Validate on restore**: The trainer validates topology matches when
   resuming. Mismatched topologies require re-sharding.
