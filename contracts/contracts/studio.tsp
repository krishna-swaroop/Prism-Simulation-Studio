import "@typespec/json-schema";
import "./common.tsp";
import "./setup.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

union CatalogStatus {
  @doc("An engine runs it; users can set it up and submit it.")
  "available",
  @doc("Listed so users see what is coming; it cannot be set up yet.")
  "planned",
}

@doc("One simulation type the Studio offers. Each has its own setup flow.")
model CatalogEntry {
  kind: Slug;
  @minLength(1) display_name: string;
  @minLength(1) summary: string;
  status: CatalogStatus;
}

@doc("The simulations the Studio lists, in display order.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/catalog/a0.json")
@extension("title", "Simulation catalog a0")
model SimCatalog {
  schema: "prism.sim.catalog";
  version: "a0";
  entries: CatalogEntry[];
}

@doc("The project revision a setup was drafted against.")
model SetupSource {
  @doc("Full commit SHA; absent for the working copy.")
  @pattern("^[0-9a-f]{40}$")
  commit?: string;
  @doc("Project file, relative to the repository root.")
  @minLength(1) project_path: string;
}

@doc("A stored setup. Writes are guarded with If-Match on its etag.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/setup-record/a0.json")
@extension("title", "Setup record a0")
model SetupRecord {
  schema: "prism.sim.setup-record";
  version: "a0";
  setup_id: string;
  project_id: string;
  @doc("Strong entity tag of the current revision; send it as If-Match.")
  etag: string;
  @minValue(1) revision: int32;
  @doc("Analysis kind the setup was drafted for; it selects the setup flow.")
  kind: Slug;
  source: SetupSource;
  created_by: string;
  created_at: utcDateTime;
  updated_at: utcDateTime;
  setup: SimSetup;
}

model SetupRecordSummary {
  setup_id: string;
  etag: string;
  revision: int32;
  kind: Slug;
  name: string;
  source: SetupSource;
  updated_at: utcDateTime;
}

@doc("What a new setup's power tree starts from: the whole tree the netlist proposes, or nothing.")
union DraftSeed {
  "inferred",
  "blank",
}

model DraftSetupRequest {
  kind: Slug;
  @minLength(1) name: string;
  @doc("Full commit SHA to draft against; absent means the working copy.")
  @pattern("^[0-9a-f]{40}$")
  commit?: string;
  @doc("Absent means the netlist's rails alone.")
  seed?: DraftSeed;
}

union JsonPatchOp {
  "add",
  "remove",
  "replace",
  "move",
  "copy",
  "test",
}

@doc("One RFC 6902 operation on the setup document.")
model JsonPatchOperation {
  `op`: JsonPatchOp;
  @doc("JSON Pointer into the setup, e.g. /loads/0/current_a.")
  path: string;
  `from`?: string;
  value?: unknown;
}

model SubmitSetupRequest {
  analysis_id: Slug;
}

union RunStatus {
  "queued",
  "running",
  "succeeded",
  "failed",
  "cancelled",
}

@doc("A submitted analysis: one Prism job running one analysis of a pinned setup.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/run/a0.json")
@extension("title", "Simulation run a0")
model SimRun {
  schema: "prism.sim.run";
  version: "a0";
  run_id: string;
  job_id: string;
  setup_id: string;
  @doc("Setup revision the run froze.")
  setup_revision: int32;
  setup_sha256: Sha256;
  analysis_id: Slug;
  @doc("Full commit SHA the run materialized; absent for the working copy.")
  @pattern("^[0-9a-f]{40}$")
  commit?: string;
  status: RunStatus;
  @doc("Why a failed run failed, or what a finished run reported; absent while queued.")
  message?: string;
  created_at: utcDateTime;
}
