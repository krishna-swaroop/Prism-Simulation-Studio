import "@typespec/http";
import "./models.tsp";

using TypeSpec.Http;

@doc("Simulation Studio surface of Prism's backend. The web UI and the MCP tools are both clients of it (sim-adr-0017).")
@service(#{ title: "Prism simulation API" })
@route("/api")
namespace Prism.Sim.Http.A0 {
  using Prism.Sim.Contracts.A0;

  @route("/sim/a0/catalog")
  @get
  op readCatalog(): SimCatalog;

  @route("/sim/a0/engines")
  @get
  op listEngines(): EngineDescriptor[];

  @route("/projects/{project_id}/sim/a0/setups")
  namespace Setups {
    @get
    op list(@path project_id: string): SetupRecordSummary[];

    @doc("Draft a setup for one analysis kind, prefilled from the project.")
    @post
    op draft(@path project_id: string, @body request: DraftSetupRequest): {
      @statusCode statusCode: 201;
      @header ETag: string;
      @body record: SetupRecord;
    };

    @route("/{setup_id}")
    @get
    op read(@path project_id: string, @path setup_id: string): {
      @header ETag: string;
      @body record: SetupRecord;
    };

    @doc("Replace the whole setup document.")
    @route("/{setup_id}")
    @put
    op replace(
      @path project_id: string,
      @path setup_id: string,
      @header("If-Match") ifMatch: string,
      @body setup: SimSetup,
    ): {
      @header ETag: string;
      @body record: SetupRecord;
    };

    @doc("Apply RFC 6902 operations to the setup document.")
    @route("/{setup_id}")
    @patch(#{ implicitOptionality: false })
    op patch(
      @path project_id: string,
      @path setup_id: string,
      @header("If-Match") ifMatch: string,
      @header("Content-Type") contentType: "application/json-patch+json",
      @body operations: JsonPatchOperation[],
    ): {
      @header ETag: string;
      @body record: SetupRecord;
    };

    @route("/{setup_id}")
    @delete
    op remove(
      @path project_id: string,
      @path setup_id: string,
      @header("If-Match") ifMatch: string,
    ): {
      @statusCode statusCode: 204;
    };

    @doc("Check the setup against its schema and the board's references.")
    @route("/{setup_id}/validate")
    @post
    op validate(@path project_id: string, @path setup_id: string): SetupReport;

    @doc("validate, plus copper connectivity from each load to its sources.")
    @route("/{setup_id}/preflight")
    @post
    op preflight(@path project_id: string, @path setup_id: string): SetupReport;

    @doc("Freeze the current revision and queue one analysis of it.")
    @route("/{setup_id}/submit")
    @post
    op submit(
      @path project_id: string,
      @path setup_id: string,
      @header("If-Match") ifMatch: string,
      @body request: SubmitSetupRequest,
    ): {
      @statusCode statusCode: 202;
      @body run: SimRun;
    };
  }

  @route("/projects/{project_id}/sim/a0/runs")
  namespace Runs {
    @get
    op list(@path project_id: string): SimRun[];

    @route("/{run_id}")
    @get
    op read(@path project_id: string, @path run_id: string): SimRun;

    @doc("The setup exactly as the run froze it.")
    @route("/{run_id}/setup")
    @get
    op readSetup(@path project_id: string, @path run_id: string): SimSetup;

    @route("/{run_id}/result")
    @get
    op readResult(@path project_id: string, @path run_id: string): SimResult;
  }
}
