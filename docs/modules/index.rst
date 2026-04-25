Module Reference
================

If you're writing a training job, start with :doc:`nn` (declare sharding),
then :doc:`training` (Trainer + callbacks), then :doc:`optim`
(DistributedOptimizer), then :doc:`data` (DataLoader). The rest are internal.

.. toctree::
   :maxdepth: 1
   :caption: Trainer surface

   nn
   training
   optim
   data
   mesh
   checkpoint
   profiling

.. toctree::
   :maxdepth: 1
   :caption: Internal — for contributors

   hub
   cloud
   node
   comm
   proto
   sync
   primitives
   graph
   auth
