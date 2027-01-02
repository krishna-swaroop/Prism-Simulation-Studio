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
  @doc("A pi-ac job that writes plane noise maps for one or more drives and frequencies instead of the sweep's results.")
  field?: FieldRequest;
}

@doc("One current drive for a plane-noise field job: a load id or a part, with amplitude (A) and phase (degrees).")
model FieldDrive {
  @doc("A load id of the pi-ac analysis, or a part reference designator.")
  drive: string;
  @doc("Current amplitude, A. Default 1.")
  @minValueExclusive(0) amplitude_a?: float64;
  @doc("Phase, degrees. Default 0 (in phase).")
  phase_deg?: float64;
}

@doc("""
  Plane noise maps across the rail layers: one or more simultaneous drives, at
  one or more frequencies. Give `drive` (1 A, 0 deg) or `drives` (at least one).
  Give `f_hz`, `frequencies_hz`, or omit both to choose default frequencies from
  the check's cavity modes and impedance peaks. Non-driven modelled parts are
  ended in their models; driven ports are excited as ideal current sources
  without their own shunt model.
  """)
model FieldRequest {
  @doc("Single frequency, Hz. Omit with `frequencies_hz` to choose from modes and peaks.")
  @minValueExclusive(0) f_hz?: float64;
  @doc("Chosen frequencies, Hz.")
  @minItems(1) frequencies_hz?: float64[];
  @doc("Single drive (load id or part) at 1 A, 0 deg.")
  drive?: string;
  @doc("Simultaneous drives, each with amplitude and phase.")
  @minItems(1) drives?: FieldDrive[];
}
