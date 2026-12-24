+++
type = "adr"
id = "sim-adr-0003"
domain = "sim"
status = "accepted"
title = "sim-worker Runs Under Prism's Job Queue"
created = "2026-10-12"
design_refs = ["docs/architecture.html"]
+++

# sim-worker Runs Under Prism's Job Queue

Prism's existing model is long-lived worker services that lease rows from
its PostgreSQL job queue and start one child process per job. Simulation
reuses that model instead of adding a new transport.

- Prism adds a `sim` worker pool and a job handler. Both are open source and
  sit behind `PRISM_SIM_STUDIO_ENABLED`.
- The handler runs `sim-worker` with a `prism.sim.job` request and a staged
  workspace.
- `sim-worker` writes `prism.sim.progress` JSONL to stdout. The handler
  forwards these to Prism job events.
- At the end, `sim-worker` writes a `prism.sim.result` manifest, which
  becomes a Prism artifact.
- Cancellation is the existing SIGTERM to the process group, followed by
  SIGKILL after the grace period.
