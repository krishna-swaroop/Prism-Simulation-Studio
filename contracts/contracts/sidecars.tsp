import "@typespec/json-schema";
import "./common.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

// The oracle fixtures' sidecar, defined here to match the code that writes it
// exactly (tests/pi_oracles/export.py); its version is an integer, unlike the
// a0 contracts.

model OracleParameter {
  value: unknown;
  @doc("Unit, or '-' for a dimensionless value; may carry a note.")
  unit: string;
}

model OracleColumn {
  name: string;
  unit: string;
}

model OracleGenerator {
  name: string;
  version: string;
  python: string;
  numpy: string;
  scipy: string;
}

@doc("""
  Provenance of an oracle CSV fixture `<name>.csv`, written beside it as
  `<name>.json`. The CSV has one header row of the column names, then rows
  printed with 17 significant digits.
  """)
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/oracle-fixture/1.json")
@extension("title", "Oracle fixture sidecar 1")
model OracleFixture {
  schema: "prism.sim.oracle-fixture";
  version: 1;
  case: string;
  description: string;
  @doc("Dotted name of the oracle function.")
  oracle: string;
  parameters: Record<OracleParameter>;
  columns: OracleColumn[];
  generator: OracleGenerator;
  @doc("ISO date of generation.")
  date: plainDate;
  @doc("SHA-256 of the canonical JSON (sorted keys, no spaces) of parameters.")
  input_hash: Sha256;
  @doc("SHA-256 of the CSV bytes.")
  csv_sha256: Sha256;
  @doc("Truncation or other convergence evidence; free form.")
  convergence: Record<unknown>;
  notes: string[];
}
