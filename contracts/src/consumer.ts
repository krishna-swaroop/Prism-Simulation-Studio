import type { paths } from "../generated/typescript/api.js";

type Json<T> = T extends { content: { "application/json": infer B } } ? B : never;

export type EngineList = Json<paths["/api/sim/a0/engines"]["get"]["responses"]["200"]>;
export type SimResultResponse = Json<
  paths["/api/projects/{project_id}/sim/a0/runs/{run_id}/result"]["get"]["responses"]["200"]
>;
export type SetupRecordResponse = Json<
  paths["/api/projects/{project_id}/sim/a0/setups/{setup_id}"]["get"]["responses"]["200"]
>;

export function engineIds(engines: EngineList): string[] {
  return engines.map((engine) => `${engine.id}@${engine.engine_version}`);
}

export function worstDrop(result: SimResultResponse): number {
  const summary = result.summary;
  const loads = summary?.kind === "dc-drop" ? summary.loads : [];
  return loads.reduce((worst: number, load) => Math.max(worst, load.max_drop_v), 0);
}

export function loadCurrent(record: SetupRecordResponse): number {
  return record.setup.loads.reduce((total: number, load) => total + load.current_a, 0);
}
