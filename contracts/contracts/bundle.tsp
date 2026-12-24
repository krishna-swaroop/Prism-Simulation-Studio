import "@typespec/json-schema";
import "./common.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

@doc("What a bundle member is. Sources are the KiCad files as read; the rest are derived.")
union BundleMemberRole {
  @doc("The .kicad_pro project file.")
  "source-project",
  @doc("The .kicad_pcb board as saved by the designer.")
  "source-board",
  @doc("A .kicad_sch sheet: the root sheet or any sub-sheet it reaches.")
  "source-schematic",
  @doc("The project's custom design rules (.kicad_dru), when present; the zone refill reads them.")
  "source-design-rules",
  @doc("The .kicad_pcb after kicad-cli refilled every zone. Present exactly when fill_provenance is refilled.")
  "refilled-board",
  @doc("The complete analytic materialization in the materializer's packed encoding.")
  "materialization",
  @doc("kicad_monkey.design.a0 design JSON. Absent when the project has no schematic.")
  "design",
  @doc("A file of the 3D viewer's assets, stored under viewer/.")
  "viewer-asset",
}

@doc("Archive-relative path: '/'-separated, no empty, '.' or '..' parts, no drive or backslash.")
@pattern("^(?!/)(?!.*(^|/)\\.{1,2}(/|$))(?!.*//)[^\\\\:]+$")
scalar ArchivePath extends string;

model BundleMember {
  role: BundleMemberRole;
  path: ArchivePath;
  sha256: Sha256;
  @minValue(0) bytes: safeint;
  @doc("Schema id of a structured member, e.g. kicad_monkey.design.a0.")
  member_schema?: string;
}

@doc("Where the copper zone fills that were materialized came from.")
union FillProvenance {
  @doc("kicad-cli refilled every zone before materialization.")
  "refilled",
  @doc("kicad-cli was not available or refill was disabled; the fills saved in the board were used.")
  "saved",
}

model ProducerVersion {
  @minLength(1) name: string;
  @minLength(1) version: string;
}

@doc("The materializer that produced the materialization member, pinned exactly.")
model MaterializerPin {
  @doc("Schema id of the materialization, e.g. kicad_monkey.materialization.a0.")
  @minLength(1) schema: string;
  @doc("Version of the packed encoding (the pack preamble's format version).")
  @minValue(0) pack_format_version: safeint;
  @doc("Producer name and version recorded inside the materialization.")
  producer: ProducerVersion;
  @doc("Source repository of the materializer crates.")
  @minLength(1) repository: string;
  @doc("Git revision of the materializer crates, full SHA-1.")
  @pattern("^[0-9a-f]{40}$")
  revision: string;
  @doc("Edge of the square (slice, tile) chunk grid, in nanometres.")
  @minValue(1) tile_size_nm: safeint;
}

model SourceBoardHash {
  path: ArchivePath;
  sha256: Sha256;
}

@doc("Saved zone fills compared with a fresh refill, after materialization.")
model FillCheck {
  @minValue(0) saved_operations: safeint;
  @minValue(0) refilled_operations: safeint;
  @doc("Zone-fill operations present in one board and not the other.")
  @minValue(0) differing_operations: safeint;
  @doc("True when the saved fills differ from the refill; the build also warns.")
  stale: boolean;
}

@doc("A name the tools generate differently for the same thing, accepted as equal.")
model CrossCheckMapping {
  @doc("Why the names are equal, e.g. single-pin-net-name.")
  @minLength(1) kind: string;
  @doc("Name in the materialized board.")
  board: string;
  @doc("Name in the design JSON.")
  design: string;
}

@doc("A finding with a stable code; the bundle is built regardless.")
model BundleWarning {
  @minLength(1) code: string;
  @minLength(1) message: string;
}

union CrossCheckStatus {
  "passed",
  "passed-with-warnings",
  @doc("Errors: an engine would join a pad to the wrong pin or net. Engines refuse the bundle.")
  "failed",
  @doc("The project has no schematic, so nothing was compared. Engines refuse the bundle.")
  "skipped",
}

@doc("Binding table against design JSON: reference designators, pad numbers, and net names. A bundle is written whatever the status; failed and skipped gate simulation only.")
model CrossCheck {
  status: CrossCheckStatus;
  @minValue(0) components_compared: safeint;
  @minValue(0) pads_compared: safeint;
  @minValue(0) nets_compared: safeint;
  mappings: CrossCheckMapping[];
  warnings: BundleWarning[];
  @doc("Cross-check errors; present and non-empty exactly when status is failed.")
  errors?: BundleWarning[];
}

@doc("Manifest stored as bundle.json, the first member of a .prism archive. It covers every other member; it does not hash itself.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/bundle-manifest/a1.json")
@extension("title", "Bundle manifest a1")
model BundleManifest {
  schema: "prism.bundle.manifest";
  version: "a1";
  @doc("Board id used in every reference (board_id:refdes.pad, ...). Version 1 bundles hold one board.")
  board_id: Slug;
  created_by: ProducerVersion;
  @doc("Optional build time. Builders omit it by default so identical inputs give identical bundles.")
  created_at?: utcDateTime;
  @doc("Every member except bundle.json, sorted by path: at least the project, the board, and the materialization.")
  @minItems(3) members: BundleMember[];
  materializer: MaterializerPin;
  @doc("Design JSON producer (kicad_monkey) and its schema.")
  design: ProducerVersion;
  fill_provenance: FillProvenance;
  @doc("kicad-cli version, when kicad-cli ran.")
  kicad_cli_version?: string;
  source_board: SourceBoardHash;
  @doc("Present exactly when fill_provenance is refilled.")
  refilled_board?: SourceBoardHash;
  @doc("Present when fills were refilled and compared.")
  fill_check?: FillCheck;
  cross_check: CrossCheck;
  @doc("Every warning of the build, including the cross-check's.")
  warnings: BundleWarning[];
}
