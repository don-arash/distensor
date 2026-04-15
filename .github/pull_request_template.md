## Summary

<!-- 1-3 bullets: what and why. -->

## Test plan

- [ ] Unit / integration tests added or updated
- [ ] `make lint` clean
- [ ] `make test` passes
- [ ] If the public API or wire protocol changed: `make proto` run and generated files committed

## Architecture impact

<!--
Check one:
- [ ] No architectural change — skip the rest.
- [ ] Architectural change — fill the section below.

A change is "architectural" if it:
  - alters a load-bearing invariant (driver-mediated execution, explicit sharding, hub/cloud split, immutable ExecutionPlan, hybrid registry),
  - changes a wire protocol, service boundary, or stored schema,
  - introduces or removes a cross-cutting dependency,
  - breaks or deprecates public API,
  - shifts a responsibility between Hub, Cloud, Worker, or Trainer.
-->

- [ ] ADR added or updated under `docs/architecture/decisions/` (or link existing ADR).
- [ ] Architecture page updated to match new reality (component, control-plane, data-plane, training-stack, worker-nodes, or supporting-systems).
- [ ] Context / overview diagrams still accurate.

## Docs

- [ ] Runbook updated if user-facing behavior changed
- [ ] Module README updated if public API changed
- [ ] `make docs-build` clean (no new warnings)
