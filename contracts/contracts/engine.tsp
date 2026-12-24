import "@typespec/json-schema";
import "./common.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

union AnalysisKind {
  "dc-drop",
  "pi-ac",
  "decoupling",
  "pdn-transient",
  "thermal",
  "loop-inductance",
}

union RunnerKind {
  @doc("Executable inside the simulation worker image.")
  "process",
}

model EngineIdentity {
  id: Slug;
  engine_version: string;
  runner: RunnerKind;
}

@doc("Capabilities an engine publishes so the worker and UI can select it.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/engine/a0.json")
@extension("title", "Engine descriptor a0")
model EngineDescriptor {
  schema: "prism.sim.engine";
  version: "a0";
  ...EngineIdentity;
  @minLength(1) display_name: string;
  @minItems(1) analyses: AnalysisKind[];
  @doc("Materialization schema ids this engine accepts, e.g. kicad_monkey.materialization.a0.")
  @minItems(1) materialization_schemas: string[];
}
