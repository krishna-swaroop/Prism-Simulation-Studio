namespace Prism.Sim.Contracts.A0;

@doc("Lowercase hex SHA-256 digest.")
@pattern("^[0-9a-f]{64}$")
scalar Sha256 extends string;

@doc("Stable identifier: lowercase letters, digits, '.', '_' and '-'.")
@pattern("^[a-z0-9][a-z0-9._-]{0,79}$")
scalar Slug extends string;

@doc("A pad on a placed component, joined to the design JSON terminal.")
model PinRef {
  @minLength(1) refdes: string;
  @minLength(1) pad: string;
}
