System Context
==============

Zoomed out: who uses disTensor and what it talks to. Use this page to orient
yourself before reading any component-level architecture doc.

For the next zoom level (services inside each box), see :doc:`overview`.
For individual components, see the Control Plane, Data Plane, Worker Nodes,
and Training Stack sections of the architecture tree.

.. mermaid::

   C4Context
       title System Context — disTensor

       Person(trainer, "Trainer", "ML engineer submitting distributed training jobs")
       Person(provider, "Compute Provider", "Runs distensor-server on their hardware")
       Person(admin, "Admin", "Operates the disTensor deployment")

       System_Boundary(ds, "disTensor") {
           System(control, "Control Plane", "Hub (gRPC) + Cloud (HTTP). Topology, auth, billing, dashboards.")
           System(mesh, "Worker Mesh", "Provider-hosted compute nodes. Execute training; sync peer-to-peer.")
       }

       System_Ext(torch, "PyTorch", "User's model, optimizer, data pipeline")
       System_Ext(storage, "Object Storage", "S3 / GCS for checkpoints and weights")
       System_Ext(idp, "Google OAuth", "User identity for the web console")

       Rel(trainer, control, "Submits runs, streams metrics", "HTTP/gRPC")
       Rel(trainer, torch, "Uses")
       Rel(trainer, mesh, "Drives training loop, per-step commands", "gRPC (control) + P2P (tensors)")
       Rel(provider, mesh, "Operates nodes")
       Rel(provider, control, "Registers, heartbeats", "gRPC")
       Rel(admin, control, "Manages accounts, audits", "HTTPS")
       Rel(control, storage, "Checkpoint metadata")
       Rel(mesh, storage, "Checkpoint shards")
       Rel(control, idp, "Sign-in", "OAuth 2.0")

Key properties shown above:

- **The trainer drives the mesh directly.** Per-step commands do not transit
  the control plane. See :doc:`/architecture/decisions/0001-driver-mediated-execution`.
- **Workers register only with the Hub.** The Cloud HTTP API never accepts
  worker writes. See :doc:`/architecture/decisions/0003-hub-cloud-split`.
- **Checkpoint data flows worker↔storage.** The control plane tracks
  metadata but does not relay tensors.
