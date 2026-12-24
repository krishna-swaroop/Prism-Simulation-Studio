import "@typespec/json-schema";
import "./common.tsp";
import "./setup.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

model EngineSelector {
  id: Slug;
  @doc("Exact engine version; omitted means the pool's default.")
  engine_version?: string;
}

model BundleRef {
  @doc("Workspace-relative path of the .prism archive.")
  path: string;
  sha256: Sha256;
}

model SetupRef {
  @doc("Workspace-relative path of the prism.sim.setup file.")
  path: string;
  sha256: Sha256;
}

@doc("One simulation job, handed to sim-worker by the Prism job handler. It runs one analysis of a setup.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/job/a0.json")
@extension("title", "Simulation job a0")
model SimJob {
  schema: "prism.sim.job";
  version: "a0";
  job_id: string;
  engine: EngineSelector;
  bundle: BundleRef;
  setup: SetupRef;
  @doc("Id of the analysis in the setup that this job runs.")
  analysis_id: Slug;
  @doc("""
    Directory, absolute or workspace-relative, where the engine keeps meshes
    between runs of a project. A run whose board, rails, terminals and mesh
    settings match an earlier one solves once on that run's mesh; only
    currents, efficiencies and voltages may differ. Omitted means every run
    builds its own mesh.
    """)
  mesh_cache_dir?: string;
  @doc("""
    Workspace-relative directory holding the files the setup's device-model
    snapshots name (Touchstone, SPICE), each under its own file name and
    checked against the snapshot's file_sha256. Omitted means no model files.
    """)
  model_dir?: string;
  @doc("A pi-ac job that writes the plane voltage at one frequency instead of the sweep's results.")
  field?: FieldRequest;
}

@doc("The plane voltage at one frequency: `drive` (a load id or a part) driven with 1 A, the parts ended in their models.")
model FieldRequest {
  @minValueExclusive(0) f_hz: float64;
  drive: string;
}
