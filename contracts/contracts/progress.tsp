import "@typespec/json-schema";
import "./engine.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

model ProgressHeader {
  schema: "prism.sim.progress";
  version: "a0";
  job_id: string;
  @doc("Monotonic per job, starting at 0.")
  @minValue(0) seq: safeint;
  at: utcDateTime;
}

model StartedEvent {
  ...ProgressHeader;
  event: "started";
  engine: EngineIdentity;
}

model StageEvent {
  ...ProgressHeader;
  event: "stage";
  @minLength(1) stage: string;
}

model FractionEvent {
  ...ProgressHeader;
  event: "progress";
  @minValue(0) @maxValue(1) fraction: float64;
  message?: string;
}

union LogLevel {
  "debug",
  "info",
  "warning",
  "error",
}

model LogEvent {
  ...ProgressHeader;
  event: "log";
  level: LogLevel;
  message: string;
}

model CompletedEvent {
  ...ProgressHeader;
  event: "completed";
  @doc("Workspace-relative path of the prism.sim.result manifest.")
  result_path: string;
}

model FailedEvent {
  ...ProgressHeader;
  event: "failed";
  @minLength(1) code: string;
  message: string;
  retryable: boolean;
}

@doc("One JSONL line written to stdout by sim-worker.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/progress/a0.json")
@discriminated(#{ envelope: "none", discriminatorPropertyName: "event" })
union ProgressEvent {
  started: StartedEvent,
  stage: StageEvent,
  progress: FractionEvent,
  log: LogEvent,
  completed: CompletedEvent,
  failed: FailedEvent,
}
