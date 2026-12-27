import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  agents,
  annotations,
  api,
  datasets,
  evaluators,
  labelSets,
  overview,
  projects,
  runs,
  setup,
} from "./client";
import type {
  AgentDetail,
  AgentDraft,
  AgentSpecExport,
  AgentSpecImport,
  AgentSummary,
  AgentVersion,
  DatasetSummary,
  Derivation,
  DerivedRowsPage,
  Overview,
  PromptSyncPullResult,
  PromptSyncStatus,
  SetupStatus,
  TrialResult,
} from "./types";

function jsonResponse(body: unknown, init: { status?: number } = {}): Response {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    headers: { "Content-Type": "application/json" },
  });
}

function noContentResponse(): Response {
  return new Response(null, { status: 204 });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("api", () => {
  it("returns parsed JSON on a 200 response", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "e1", name: "Judge" }));

    const result = await api<{ id: string; name: string }>(
      "/api/evaluators/e1",
    );

    expect(result).toEqual({ id: "e1", name: "Judge" });
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("throws ApiError carrying type, status, and message on an error body", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { type: "ConfigError", message: "score_field is invalid" } },
        { status: 422 },
      ),
    );

    const error = await api("/api/evaluators").catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.type).toBe("ConfigError");
    expect(error.status).toBe(422);
    expect(error.message).toBe("score_field is invalid");
  });

  it("handles a non-JSON error body without crashing", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("<html>Internal Server Error</html>", {
        status: 500,
        headers: { "Content-Type": "text/html" },
      }),
    );

    const error = await api("/api/runs").catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.status).toBe(500);
    expect(typeof error.message).toBe("string");
    expect(error.message.length).toBeGreaterThan(0);
  });
});

describe("resource helpers", () => {
  it("evaluators.create POSTs JSON to /api/evaluators", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "e1" }));

    await evaluators.create({ name: "Judge" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify({ name: "Judge" }));
    expect(new Headers(init?.headers).get("Content-Type")).toBe(
      "application/json",
    );
  });

  it("datasets.patchRowData PATCHes the row URL", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({
          id: "r1",
          dataset_id: "d1",
          idx: 0,
          data: { note: "off" },
        }),
      );

    await datasets.patchRowData("r1", { data: { note: "off" } });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/rows/r1");
    expect(init?.method).toBe("PATCH");
    expect(init?.body).toBe(JSON.stringify({ data: { note: "off" } }));
  });
});

// The version routes have no evaluator-id segment; these three currently build a
// wrong path and 404 at runtime. Each assertion must fail against the pre-fix code.
describe("evaluator version path bug", () => {
  it("updateVersion PATCHes /api/evaluators/versions/{vid} with no evaluator id", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "v1" }));

    await evaluators.updateVersion("ev1", "v1", { notes: "tweak" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/versions/v1");
    expect(init?.method).toBe("PATCH");
  });

  it("copyVersion POSTs /api/evaluators/versions/{vid}/copy with no evaluator id", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "v2" }));

    await evaluators.copyVersion("ev1", "v1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/versions/v1/copy");
    expect(init?.method).toBe("POST");
  });

  it("exportScript GETs /api/evaluators/versions/{vid}/export with no evaluator id", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ source: "def evaluate(): ..." }));

    await evaluators.exportScript("ev1", "v1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/versions/v1/export");
    expect(init?.method ?? "GET").toBe("GET");
  });

  it("exportScript resolves to the source string inside the response envelope", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ source: "def evaluate(): ..." }),
    );

    const source = await evaluators.exportScript("ev1", "v1");

    expect(source).toBe("def evaluate(): ...");
  });
});

// The new export endpoints return a `{files: {name -> contents}}` envelope for
// both entities and both forms. `exportFiles` unwraps to the inner map so callers
// never see the envelope, mirroring how `exportScript` returns just `.source`.
// `split` is a JSON-only query param ("true" for the split layout, "false" for
// bundled); the "code" form never sends it. The dataset variant threads an
// optional `versionId` into `version_id`, omitting the param entirely when absent.
describe("export files client helpers", () => {
  it("evaluators.exportFiles code GETs export.py with no split param", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({ files: { "refusal.py": "def evaluate(): ..." } }),
      );

    await evaluators.exportFiles("v1", "code", "bundled");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/versions/v1/export.py");
    expect(init?.method ?? "GET").toBe("GET");
    // The code form is a single-file Python script; layout must not leak a query param.
    expect(String(url)).not.toContain("split");
  });

  it("evaluators.exportFiles code ignores a split layout and sends no query param", async () => {
    // Even when the caller asks for "split", the code form is a single Python
    // script; layout must not leak into the URL for the "code" branch.
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({ files: { "refusal.py": "def evaluate(): ..." } }),
      );

    await evaluators.exportFiles("v1", "code", "split");

    const [url] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/versions/v1/export.py");
    expect(String(url)).not.toContain("split");
    expect(String(url)).not.toContain("?");
  });

  it("evaluators.exportFiles json bundled GETs export.json with split=false", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ files: { "refusal.json": "{}" } }));

    await evaluators.exportFiles("v1", "json", "bundled");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/versions/v1/export.json?split=false");
    expect(init?.method ?? "GET").toBe("GET");
  });

  it("evaluators.exportFiles json split GETs export.json with split=true", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({ files: { "refusal.agent.json": "{}" } }),
      );

    await evaluators.exportFiles("v1", "json", "split");

    const [url] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/versions/v1/export.json?split=true");
  });

  it("evaluators.exportFiles resolves to the inner files map", async () => {
    const files = { "refusal.agent.json": "{}", "refusal.dataset.json": "{}" };
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ files }));

    const result = await evaluators.exportFiles("v1", "json", "split");

    expect(result).toEqual(files);
  });

  it("evaluators.exportFiles surfaces a non-OK response as a rejection", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { type: "NotFoundError", message: "no such version" } },
        { status: 404 },
      ),
    );

    const error = await evaluators
      .exportFiles("missing", "json", "bundled")
      .catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.status).toBe(404);
    expect(error.type).toBe("NotFoundError");
  });

  it("datasets.exportFiles code GETs export.py with no query params", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({ files: { "refusal_dataset.py": "# ..." } }),
      );

    await datasets.exportFiles("d1", "code", { layout: "bundled" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/d1/export.py");
    expect(init?.method ?? "GET").toBe("GET");
    expect(String(url)).not.toContain("split");
    expect(String(url)).not.toContain("version_id");
  });

  it("datasets.exportFiles code drops version_id and layout even when supplied", async () => {
    // The code form is a bare .py module: neither a provided versionId nor a
    // "split" layout may surface as a query param on the "code" branch.
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({ files: { "refusal_dataset.py": "# ..." } }),
      );

    await datasets.exportFiles("d1", "code", {
      versionId: "v1",
      layout: "split",
    });

    const [url] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/d1/export.py");
    expect(String(url)).not.toContain("version_id");
    expect(String(url)).not.toContain("split");
    expect(String(url)).not.toContain("?");
  });

  it("datasets.exportFiles json includes version_id when given", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ files: { "refusal.json": "{}" } }));

    await datasets.exportFiles("d1", "json", {
      versionId: "v1",
      layout: "bundled",
    });

    const [url] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/d1/export.json?version_id=v1&split=false");
  });

  it("datasets.exportFiles json omits version_id entirely when not supplied", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ files: { "refusal.json": "{}" } }));

    await datasets.exportFiles("d1", "json", { layout: "split" });

    const [url] = fetchMock.mock.calls[0];
    // Absent optional params are dropped, never string-concatenated as `version_id=undefined`.
    expect(url).toBe("/api/datasets/d1/export.json?split=true");
    expect(String(url)).not.toContain("version_id");
  });

  it("datasets.exportFiles resolves to the inner files map", async () => {
    const files = { "refusal.dataset.json": "{}" };
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ files }));

    const result = await datasets.exportFiles("d1", "json", {
      layout: "bundled",
    });

    expect(result).toEqual(files);
  });

  it("datasets.exportFiles surfaces a non-OK response as a rejection", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { type: "NotFoundError", message: "no such dataset" } },
        { status: 404 },
      ),
    );

    const error = await datasets
      .exportFiles("missing", "json", { layout: "bundled" })
      .catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.status).toBe(404);
  });
});

describe("manual CRUD helpers", () => {
  it("evaluators.update PATCHes /api/evaluators/{id}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "ev1", name: "Renamed" }));

    await evaluators.update("ev1", { name: "Renamed" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/ev1");
    expect(init?.method).toBe("PATCH");
    expect(init?.body).toBe(JSON.stringify({ name: "Renamed" }));
  });

  it("evaluators.deleteVersion DELETEs /api/evaluators/versions/{vid}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(noContentResponse());

    await evaluators.deleteVersion("ev1", "v1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/versions/v1");
    expect(init?.method).toBe("DELETE");
  });

  it("datasets.update PATCHes /api/datasets/{id}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "d1", name: "Renamed" }));

    await datasets.update("d1", { name: "Renamed" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/d1");
    expect(init?.method).toBe("PATCH");
    expect(init?.body).toBe(JSON.stringify({ name: "Renamed" }));
  });

  it("datasets.addRows POSTs {rows} to /api/datasets/{id}/rows and returns the rows", async () => {
    const created = [{ id: "r1" }, { id: "r2" }];
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(created));

    const rows = [{ text: "a" }, { text: "b" }];
    const result = await datasets.addRows("d1", rows);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/d1/rows");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify({ rows }));
    expect(result).toEqual(created);
  });

  it("datasets.deleteRow DELETEs /api/datasets/rows/{rowId}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(noContentResponse());

    await datasets.deleteRow("r1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/rows/r1");
    expect(init?.method).toBe("DELETE");
  });
});

// Seeded generation: a dataset's shape can be derived from an evaluator version,
// and an evaluator's columns from a dataset. Only content-steering fields are
// optional; the shape always comes from the source, so the client just forwards
// whatever the caller supplies.
describe("seeded generation client helpers", () => {
  it("generateFromVersion POSTs the full body to /api/datasets/generate-from-version", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ dataset: { id: "d1" }, row_count: 5 }));

    const payload = {
      version_id: "v1",
      name: "Seeded from v1",
      description: "test data",
      instructions: "make it varied",
      extra_columns: ["notes"],
      column_notes: { input: "keep it short" },
      include_labels: true,
      label_guidance: "assign the strictest applicable label",
      count: 5,
    };
    await datasets.generateFromVersion(payload);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/generate-from-version");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(payload));
    expect(new Headers(init?.headers).get("Content-Type")).toBe(
      "application/json",
    );
  });

  it("generateFromVersion omits optional fields left unset from the body", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ dataset: { id: "d1" }, row_count: 3 }));

    const payload = { version_id: "v1", name: "Minimal", count: 3 };
    await datasets.generateFromVersion(payload);

    const [, init] = fetchMock.mock.calls[0];
    // JSON.stringify drops undefined keys, so the wire body must contain only the
    // three fields the caller actually supplied.
    expect(init?.body).toBe(JSON.stringify(payload));
    const parsed = JSON.parse(init?.body as string);
    expect(Object.keys(parsed).sort()).toEqual(["count", "name", "version_id"]);
  });

  it("generateFromVersion returns the DatasetCreated envelope", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ dataset: { id: "d1", name: "Seeded" }, row_count: 5 }),
    );

    const result = await datasets.generateFromVersion({
      version_id: "v1",
      name: "Seeded",
      count: 5,
    });

    expect(result).toEqual({
      dataset: { id: "d1", name: "Seeded" },
      row_count: 5,
    });
  });

  it("datasets.generate still POSTs to /api/datasets/generate and forwards instructions", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ dataset: { id: "d1" }, row_count: 4 }));

    const payload = {
      name: "Blank seeded",
      columns: ["input", "output"],
      label_schema: {
        kind: "categorical" as const,
        labels: ["pass", "fail"],
        minimum: null,
        maximum: null,
      },
      instructions: "vary the tone",
      count: 4,
    };
    await datasets.generate(payload);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/generate");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(payload));
    expect(JSON.parse(init?.body as string).instructions).toBe("vary the tone");
  });

  it("datasets.listLogfireHosted GETs /api/datasets/logfire-hosted", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse([
          { id: "1", name: "qa-set", description: "Q&A", case_count: 12 },
        ]),
      );
    await datasets.listLogfireHosted();
    expect(fetchMock.mock.calls[0][0]).toBe("/api/datasets/logfire-hosted");
  });

  it("datasets.fromLogfireHosted POSTs to /api/datasets/from-logfire-hosted", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ dataset: { id: "d1" }, row_count: 2 }));
    await datasets.fromLogfireHosted({
      source_name: "qa-set",
      name: "local-copy",
    });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/from-logfire-hosted");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(
      JSON.stringify({ source_name: "qa-set", name: "local-copy" }),
    );
  });

  it("evaluators.generate forwards dataset_id and column_notes to /api/evaluators/generate", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({ name: "Judge", required_columns: ["input"] }),
      );

    const payload = {
      criteria: "score for helpfulness",
      dataset_id: "d1",
      column_notes: { input: "the user prompt" },
    };
    await evaluators.generate(payload);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/evaluators/generate");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(payload));
    const parsed = JSON.parse(init?.body as string);
    expect(parsed.dataset_id).toBe("d1");
    expect(parsed.column_notes).toEqual({ input: "the user prompt" });
  });
});

describe("ApiError detail", () => {
  it("carries error.detail from a 409 ReferencedError body", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        {
          error: {
            type: "ReferencedError",
            message: "m",
            detail: { run_count: 4 },
          },
        },
        { status: 409 },
      ),
    );

    const error = await api("/api/evaluators/ev1").catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.type).toBe("ReferencedError");
    expect(error.status).toBe(409);
    expect(error.detail?.run_count).toBe(4);
  });

  it("leaves detail null when the error body has no detail", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { type: "ConfigError", message: "score_field is invalid" } },
        { status: 422 },
      ),
    );

    const error = await api("/api/evaluators").catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.detail).toBeNull();
  });
});

// The Overview endpoint is read-only and drives the new landing page. It follows the
// same GET-and-parse shape as the other resource getters, so it must both hit the
// right path and surface an ApiError on a non-OK response.
describe("overview client helper", () => {
  it("overview.get GETs /api/overview and returns the parsed body", async () => {
    const body: Overview = {
      evaluator_count: 3,
      dataset_count: 2,
      run_count: 5,
      total_rows: 120,
      labeled_rows: 80,
      best_accuracy: 0.92,
      latest_run: {
        id: "run1",
        dataset_name: "Support tickets",
        status: "completed",
        accuracy: 0.88,
        finished_at: "2026-08-07T12:00:00Z",
      },
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(body));

    const result = await overview.get();

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/overview");
    // No method means the default GET; overview is strictly read-only.
    expect(init?.method ?? "GET").toBe("GET");
    expect(result).toEqual(body);
  });

  it("overview.get tolerates a null latest_run and null best_accuracy on an empty workspace", async () => {
    const body: Overview = {
      evaluator_count: 0,
      dataset_count: 0,
      run_count: 0,
      total_rows: 0,
      labeled_rows: 0,
      best_accuracy: null,
      latest_run: null,
    };
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(body));

    const result = await overview.get();

    expect(result.latest_run).toBeNull();
    expect(result.best_accuracy).toBeNull();
  });

  it("overview.get surfaces an ApiError on a non-OK response", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { type: "Error", message: "overview unavailable" } },
        { status: 500 },
      ),
    );

    const error = await overview.get().catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.status).toBe(500);
    expect(error.message).toBe("overview unavailable");
  });
});

// The setup endpoint reports which keys are configured and accepts POSTs that write
// them to the local config. Responses never include key values.
describe("setup client helper", () => {
  const body: SetupStatus = {
    keys: [
      {
        name: "gateway_api_key",
        set: true,
        required: true,
        label: "Pydantic AI Gateway key",
        command: "valcore config set-key",
        purpose: "Runs evaluators and generates evaluators and datasets.",
        explanation: "Gateway explanation.",
        from_env: false,
      },
      {
        name: "logfire_token",
        set: false,
        required: false,
        label: "Logfire tracing token",
        command: "valcore config set-logfire-token",
        purpose: "Sends valcore traces to your valcore Logfire project.",
        explanation: "Tracing explanation.",
        from_env: false,
      },
      {
        name: "logfire_read_key",
        set: false,
        required: false,
        label: "Logfire read key",
        command: "valcore config set-logfire-read-key",
        purpose: "Queries traces in the source project.",
        explanation: "Read explanation.",
        from_env: false,
      },
      {
        name: "logfire_write_key",
        set: false,
        required: false,
        label: "Logfire write key",
        command: "valcore config set-logfire-write-key",
        purpose: "Pushes datasets to your valcore Logfire project.",
        explanation: "Write explanation.",
        from_env: false,
      },
    ],
    default_model: "gateway/anthropic:claude-sonnet-5",
    local_cli_default: null,
    local_cli_options: ["claude", "codex", "cursor"],
    logfire_explore_url: null,
    logfire_traces_url: null,
    logfire_datasets_url: null,
    logfire_frontend: {
      trace_url: null,
      token_set: false,
      session_replay: false,
    },
  };

  it("setup.get GETs /api/setup and returns the parsed SetupStatus with all four keys", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(body));

    const result = await setup.get();

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/setup");
    expect(init?.method ?? "GET").toBe("GET");
    expect(result).toEqual(body);
    expect(result.keys.map((k) => k.name)).toEqual([
      "gateway_api_key",
      "logfire_token",
      "logfire_read_key",
      "logfire_write_key",
    ]);
  });

  it("setup.save POSTs the payload to /api/setup", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(body));

    const result = await setup.save({ logfire_read_key: "lf-read" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/setup");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify({ logfire_read_key: "lf-read" }));
    expect(result).toEqual(body);
  });

  it("setup.frontendTelemetry fetches the public browser runtime configuration", async () => {
    const frontend = {
      enabled: true,
      trace_url: "https://logfire-us.pydantic.dev/v1/traces",
      token: "lf-frontend-public",
      session_replay: true,
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(frontend));

    const result = await setup.frontendTelemetry();

    expect(fetchMock.mock.calls[0][0]).toBe("/api/setup/frontend-telemetry");
    expect(result).toEqual(frontend);
  });

  it("setup.get accepts an optional project query param", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(body));

    await setup.get("prod app");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/setup?project=prod%20app");
  });

  it("projects client calls /api/projects endpoints", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ active_project: "default", projects: [] }));

    await projects.list();
    expect(fetchMock.mock.calls[0][0]).toBe("/api/projects");

    fetchMock.mockResolvedValueOnce(jsonResponse({ slug: "prod" }));
    await projects.create({ name: "Prod", activate: true });
    expect(fetchMock.mock.calls[1][0]).toBe("/api/projects");
    expect(fetchMock.mock.calls[1][1]?.method).toBe("POST");

    fetchMock.mockResolvedValueOnce(jsonResponse({ slug: "prod", active: true }));
    await projects.activate("prod");
    expect(fetchMock.mock.calls[2][0]).toBe("/api/projects/prod/activate");
    expect(fetchMock.mock.calls[2][1]?.method).toBe("POST");

    fetchMock.mockResolvedValueOnce(jsonResponse({ status: "deleted", active_project: "default" }));
    await projects.remove("prod");
    expect(fetchMock.mock.calls[3][0]).toBe("/api/projects/prod");
    expect(fetchMock.mock.calls[3][1]?.method).toBe("DELETE");
  });

  it("setup.get surfaces a non-OK response as a rejection", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { type: "Error", message: "setup unavailable" } },
        { status: 500 },
      ),
    );

    const error = await setup.get().catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.status).toBe(500);
    expect(error.message).toBe("setup unavailable");
  });

  it("exposes get and save", () => {
    expect(Object.keys(setup).sort()).toEqual([
      "frontendTelemetry",
      "get",
      "save",
    ]);
  });
});

// The dataset list items carry row and labeled-row counts (DatasetSummary), unlike a
// single-dataset fetch (Dataset). This exercises that the type round-trips both fields.
describe("dataset count fields", () => {
  it("datasets.list round-trips row_count and labeled_count on each item", async () => {
    const items: DatasetSummary[] = [
      {
        id: "d1",
        created_at: "2026-08-07T00:00:00Z",
        name: "Support tickets",
        description: "",
        columns: ["input", "output"],
        row_count: 42,
        labeled_count: 30,
      },
    ];
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(items));

    const result = await datasets.list();

    const [url] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets");
    expect(result).toEqual(items);
    expect(result[0].row_count).toBe(42);
    expect(result[0].labeled_count).toBe(30);
  });
});

describe("label set client helpers", () => {
  it("labelSets.list GETs /api/datasets/{id}/label-sets", async () => {
    const items = [
      {
        id: "ls1",
        created_at: "2026-01-01T00:00:00Z",
        dataset_id: "d1",
        name: "quality",
        description: "",
        kind: "categorical",
        labels: [{ name: "good", description: "" }],
        minimum: null,
        maximum: null,
        annotated_count: 2,
        row_count: 5,
      },
    ];
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(items));

    const result = await labelSets.list("d1");

    expect(fetchMock.mock.calls[0][0]).toBe("/api/datasets/d1/label-sets");
    expect(result).toEqual(items);
  });

  it("labelSets.create POSTs to /api/datasets/{id}/label-sets", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({
          id: "ls1",
          created_at: "2026-01-01T00:00:00Z",
          dataset_id: "d1",
          name: "quality",
          description: "",
          kind: "categorical",
          labels: [],
          minimum: null,
          maximum: null,
        }),
      );

    const body = { name: "quality", kind: "categorical" as const, labels: [] };
    await labelSets.create("d1", body);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/datasets/d1/label-sets");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(body));
  });

  it("labelSets.get GETs /api/label-sets/{id}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "ls1" }));
    await labelSets.get("ls1");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/label-sets/ls1");
  });

  it("labelSets.update PATCHes /api/label-sets/{id}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "ls1" }));
    await labelSets.update("ls1", { name: "renamed" });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/label-sets/ls1");
    expect(init?.method).toBe("PATCH");
    expect(init?.body).toBe(JSON.stringify({ name: "renamed" }));
  });

  it("labelSets.remove DELETEs /api/label-sets/{id}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(noContentResponse());
    await labelSets.remove("ls1");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/label-sets/ls1");
    expect(init?.method).toBe("DELETE");
  });

  it("labelSets.rows GETs /api/label-sets/{id}/rows with limit/offset", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({
          rows: [],
          total: 0,
          annotated_count: 0,
          limit: 100,
          offset: 0,
        }),
      );
    await labelSets.rows("ls1", { limit: 100, offset: 0 });
    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/label-sets/ls1/rows?limit=100&offset=0",
    );
  });

  it("labelSets.rows GETs the bare path when no params are given", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({
          rows: [],
          total: 0,
          annotated_count: 0,
          limit: 100,
          offset: 0,
        }),
      );
    await labelSets.rows("ls1");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/label-sets/ls1/rows");
  });
});

describe("annotation client helpers", () => {
  it("annotations.get GETs the row's annotation", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(null));
    await annotations.get("ls1", "r1");
    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/label-sets/ls1/rows/r1/annotation",
    );
  });

  it("annotations.put PUTs the annotation body", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({
          id: "a1",
          label_set_id: "ls1",
          dataset_row_id: "r1",
          labels: ["good"],
          value: null,
          suggested_labels: null,
          suggested_value: null,
          source: "manual",
          reasoning: null,
          description: null,
        }),
      );
    const body = { labels: ["good"], value: null, description: null };
    await annotations.put("ls1", "r1", body);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/label-sets/ls1/rows/r1/annotation");
    expect(init?.method).toBe("PUT");
    expect(init?.body).toBe(JSON.stringify(body));
  });

  it("annotations.remove DELETEs the annotation", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(noContentResponse());
    await annotations.remove("ls1", "r1");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/label-sets/ls1/rows/r1/annotation");
    expect(init?.method).toBe("DELETE");
  });

  it("annotations.accept POSTs to the accept endpoint", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({
          id: "a1",
          label_set_id: "ls1",
          dataset_row_id: "r1",
          labels: ["good"],
          value: null,
          suggested_labels: ["good"],
          suggested_value: null,
          source: "accepted",
          reasoning: null,
          description: null,
        }),
      );
    await annotations.accept("ls1", "r1");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/label-sets/ls1/rows/r1/annotation/accept");
    expect(init?.method).toBe("POST");
  });
});

describe("runs.coverage client helper", () => {
  it("GETs /api/runs/coverage with dataset_id and version_id", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({ label_set_id: "ls1", total_rows: 10, labeled_rows: 6 }),
      );
    const result = await runs.coverage("d1", "v1");
    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/runs/coverage?dataset_id=d1&version_id=v1",
    );
    expect(result).toEqual({
      label_set_id: "ls1",
      total_rows: 10,
      labeled_rows: 6,
    });
  });
});

describe("runs.create derivation client helper", () => {
  it("forwards derivation_id when creating an evaluator run over a derivation", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "run1" }));
    const payload = {
      kind: "eval",
      version_id: "ev1",
      dataset_id: "ds1",
      derivation_id: "der1",
    };

    await runs.create({
      kind: "eval",
      version_id: "ev1",
      dataset_id: "ds1",
      derivation_id: "der1",
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/runs");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(payload));
  });

  it("omits derivation_id when creating a run on the base dataset", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ id: "run1" }));
    const payload = {
      kind: "validation",
      version_id: "ev1",
      dataset_id: "ds1",
    };

    await runs.create(payload);

    const [, init] = fetchMock.mock.calls[0];
    expect(init?.body).toBe(JSON.stringify(payload));
    expect(JSON.parse(init?.body as string)).not.toHaveProperty(
      "derivation_id",
    );
  });
});

// The Agent entity mirrors the Evaluator/Dataset resource-object idiom: one plain
// object exporting methods built on `api<T>` and `jsonBody`. `remove`/`removeVersion`
// follow the `datasets.remove` naming precedent (never `delete*`, a reserved word).
describe("agents client helpers", () => {
  const agentSummary: AgentSummary = {
    id: "a1",
    created_at: "2026-09-01T00:00:00Z",
    name: "Support triager",
    description: "Classifies incoming tickets",
    active_version_id: "av1",
    version_count: 2,
  };

  const agentVersion: AgentVersion = {
    id: "av1",
    created_at: "2026-09-01T00:00:00Z",
    agent_id: "a1",
    version_name: "v1",
    notes: "",
    frozen: false,
    model: "gateway/anthropic:claude-sonnet-5",
    spec: { name: "triager", instructions: "Classify the ticket." },
    prompt_template: "{{ input }}",
    required_columns: ["input"],
    deps_mapping: {},
    output_fields: [],
    response_columns: ["output"],
  };

  it("agents.list GETs /api/agents and returns the parsed body", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse([agentSummary]));

    const result = await agents.list();

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents");
    expect(init?.method ?? "GET").toBe("GET");
    expect(result).toEqual([agentSummary]);
  });

  it("agents.create POSTs JSON to /api/agents", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(agentSummary));

    const body = {
      name: "Support triager",
      description: "Classifies incoming tickets",
    };
    await agents.create(body);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(body));
    expect(new Headers(init?.headers).get("Content-Type")).toBe(
      "application/json",
    );
  });

  it("agents.create omits an unset description from the body", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(agentSummary));

    await agents.create({ name: "Support triager" });

    const [, init] = fetchMock.mock.calls[0];
    expect(init?.body).toBe(JSON.stringify({ name: "Support triager" }));
  });

  it("agents.generate POSTs {prompt} to /api/agents/generate and returns the draft", async () => {
    const draft: AgentDraft = {
      version_name: "v1",
      spec: { instructions: "...", capabilities: [{ Planning: {} }] },
      prompt_template: "Answer {question}.",
      required_columns: ["question"],
      deps_mapping: {},
      output_fields: [],
      rationale: "Why this draft looks the way it does.",
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(draft));

    const result = await agents.generate({ prompt: "Answer billing questions" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/generate");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(
      JSON.stringify({ prompt: "Answer billing questions" }),
    );
    expect(new Headers(init?.headers).get("Content-Type")).toBe(
      "application/json",
    );
    expect(result).toEqual(draft);
  });

  it("agents.get GETs /api/agents/{id} and returns an AgentDetail envelope", async () => {
    const detail: AgentDetail = {
      agent: agentSummary,
      versions: [agentVersion],
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(detail));

    const result = await agents.get("a1");

    expect(fetchMock.mock.calls[0][0]).toBe("/api/agents/a1");
    expect(result).toEqual(detail);
  });

  it("agents.update PATCHes /api/agents/{id}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ ...agentSummary, name: "Renamed" }));

    await agents.update("a1", { name: "Renamed" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1");
    expect(init?.method).toBe("PATCH");
    expect(init?.body).toBe(JSON.stringify({ name: "Renamed" }));
  });

  it("agents.remove DELETEs /api/agents/{id}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(noContentResponse());

    await agents.remove("a1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1");
    expect(init?.method).toBe("DELETE");
  });

  it("agents.listVersions GETs /api/agents/{id}/versions", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse([agentVersion]));

    const result = await agents.listVersions("a1");

    expect(fetchMock.mock.calls[0][0]).toBe("/api/agents/a1/versions");
    expect(result).toEqual([agentVersion]);
  });

  it("agents.createVersion POSTs the full body to /api/agents/{id}/versions", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(agentVersion));

    const body = {
      version_name: "v1",
      model: "gateway/anthropic:claude-sonnet-5",
      spec: { name: "triager", instructions: "Classify the ticket." },
      prompt_template: "{{ input }}",
      required_columns: ["input"],
      deps_mapping: { topic: "input" },
    };
    await agents.createVersion("a1", body);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1/versions");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(body));
  });

  it("agents.createVersion omits optional fields left unset from the body", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(agentVersion));

    const body = {
      version_name: "v1",
      model: "gateway/anthropic:claude-sonnet-5",
      spec: {},
      prompt_template: "{{ input }}",
      required_columns: ["input"],
    };
    await agents.createVersion("a1", body);

    const [, init] = fetchMock.mock.calls[0];
    const parsed = JSON.parse(init?.body as string);
    expect(Object.keys(parsed).sort()).toEqual([
      "model",
      "prompt_template",
      "required_columns",
      "spec",
      "version_name",
    ]);
  });

  it("agents.updateVersion PATCHes /api/agents/versions/{vid} with no agent id", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(agentVersion));

    await agents.updateVersion("av1", { notes: "tweak" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/versions/av1");
    expect(init?.method).toBe("PATCH");
    expect(init?.body).toBe(JSON.stringify({ notes: "tweak" }));
  });

  it("agents.freezeVersion POSTs /api/agents/versions/{vid}/freeze", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ ...agentVersion, frozen: true }));

    const result = await agents.freezeVersion("av1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/versions/av1/freeze");
    expect(init?.method).toBe("POST");
    expect(result.frozen).toBe(true);
  });

  it("agents.copyVersion POSTs {version_name} to /api/agents/versions/{vid}/copy", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        jsonResponse({ ...agentVersion, id: "av2", version_name: "v2" }),
      );

    await agents.copyVersion("av1", "v2");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/versions/av1/copy");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify({ version_name: "v2" }));
  });

  it("agents.removeVersion DELETEs /api/agents/versions/{vid}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(noContentResponse());

    await agents.removeVersion("av1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/versions/av1");
    expect(init?.method).toBe("DELETE");
  });

  it("agents.exportVersion GETs /api/agents/versions/{vid}/export", async () => {
    const exportBody: AgentSpecExport = {
      filename: "triager.agent.json",
      content: "{}",
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(exportBody));

    const result = await agents.exportVersion("av1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/versions/av1/export");
    expect(init?.method ?? "GET").toBe("GET");
    expect(result).toEqual(exportBody);
  });

  it("agents.importSpec POSTs {content, format} to /api/agents/import", async () => {
    const importBody: AgentSpecImport = {
      spec: { name: "triager" },
      model: "gateway/anthropic:claude-sonnet-5",
      prompt_template: "{{ input }}",
      required_columns: ["input"],
      deps_mapping: {},
      output_fields: [],
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(importBody));

    const result = await agents.importSpec("name: triager", "yaml");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/import");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(
      JSON.stringify({ content: "name: triager", format: "yaml" }),
    );
    expect(result).toEqual(importBody);
  });

  it("agents.trial POSTs to /api/agents/versions/{vid}/trial", async () => {
    const trialResult: TrialResult = {
      prompt: "rendered prompt",
      deps: {},
      output: { label: "billing" },
      response_columns: ["label"],
      latency_ms: 120,
      usage: { input_tokens: 10, output_tokens: 5 },
      error: null,
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(trialResult));

    const body = { row_id: "r1" };
    const result = await agents.trial("av1", body);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/versions/av1/trial");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(body));
    expect(result).toEqual(trialResult);
  });

  it("agents.trial surfaces a run-time error inside the TrialResult rather than throwing", async () => {
    const trialResult: TrialResult = {
      prompt: "rendered prompt",
      deps: {},
      output: {},
      response_columns: [],
      latency_ms: 40,
      usage: null,
      error: "model timed out",
    };
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(trialResult));

    const result = await agents.trial("av1", { inputs: { input: "hi" } });

    expect(result.error).toBe("model timed out");
  });

  it("agents.saveDerivation POSTs to /api/agents/versions/{vid}/derivations", async () => {
    const derivation: Derivation = {
      id: "d1",
      created_at: "2026-09-02T00:00:00Z",
      dataset_id: "ds1",
      dataset_name: "Support tickets",
      agent_version_id: "av1",
      agent_name: "Support triager",
      version_name: "v1",
      ordinal: 1,
      response_columns: ["label"],
      response_count: 2,
      state: "saved",
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(derivation));

    const body = {
      dataset_id: "ds1",
      entries: [
        {
          row_id: "r1",
          data: { label: "billing" },
          latency_ms: 100,
          usage: null,
          error: null,
        },
        {
          row_id: "r2",
          data: { label: "sales" },
          latency_ms: 90,
          usage: null,
          error: null,
        },
      ],
    };
    const result = await agents.saveDerivation("av1", body);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/versions/av1/derivations");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify(body));
    expect(result).toEqual(derivation);
  });

  const derivation: Derivation = {
    id: "d1",
    created_at: "2026-09-02T00:00:00Z",
    dataset_id: "ds1",
    dataset_name: "Support tickets",
    agent_version_id: "av1",
    agent_name: "Support triager",
    version_name: "v1",
    ordinal: 1,
    response_columns: ["label"],
    response_count: 2,
    state: "saved",
  };

  it("agents.acceptDerivation POSTs the staged derivation save endpoint with no body", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(derivation));

    const result = await agents.acceptDerivation("d1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/derivations/d1/save");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBeUndefined();
    expect(result).toEqual(derivation);
  });

  it("agents.deleteDerivation DELETEs a derivation and resolves without a body", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(noContentResponse());

    await expect(agents.deleteDerivation("d1")).resolves.toBeUndefined();

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/derivations/d1");
    expect(init?.method).toBe("DELETE");
  });

  it("agents.listDerivations produces ?dataset_id=<id> when only datasetId is given", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse([]));

    await agents.listDerivations({ datasetId: "d1" });

    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/agents/derivations?dataset_id=d1",
    );
  });

  it("agents.listDerivations produces ?agent_version_id=<id> when only agentVersionId is given", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse([]));

    await agents.listDerivations({ agentVersionId: "av1" });

    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/agents/derivations?agent_version_id=av1",
    );
  });

  it("agents.listDerivations combines both params when both are given", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse([]));

    await agents.listDerivations({ datasetId: "d1", agentVersionId: "av1" });

    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/agents/derivations?dataset_id=d1&agent_version_id=av1",
    );
  });

  it("agents.listDerivations includes staged derivations only when requested", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse([derivation]));

    await agents.listDerivations({ includeStaged: true });

    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/agents/derivations?include_staged=true",
    );
  });

  it("agents.listDerivations omits include_staged when false", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse([]));

    await agents.listDerivations({ includeStaged: false });

    expect(fetchMock.mock.calls[0][0]).toBe("/api/agents/derivations");
    expect(String(fetchMock.mock.calls[0][0])).not.toContain("include_staged");
  });

  it("agents.listDerivations produces no query string at all when given {}", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse([]));

    await agents.listDerivations({});

    expect(fetchMock.mock.calls[0][0]).toBe("/api/agents/derivations");
    expect(String(fetchMock.mock.calls[0][0])).not.toContain("?");
  });

  it("agents.derivedRows GETs /api/agents/derivations/{derivationId}/rows", async () => {
    const page: DerivedRowsPage = {
      columns: ["input", "label"],
      rows: [
        {
          row_id: "r1",
          idx: 0,
          data: { input: "hi", label: "billing" },
          latency_ms: 100,
          error: null,
        },
      ],
    };
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(page));

    const result = await agents.derivedRows("d1");

    expect(fetchMock.mock.calls[0][0]).toBe("/api/agents/derivations/d1/rows");
    expect(result).toEqual(page);
  });

  it("agents.get surfaces a non-OK response as an ApiError carrying the server's message", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { type: "NotFoundError", message: "no such agent" } },
        { status: 404 },
      ),
    );

    const error = await agents.get("missing").catch((e) => e);

    expect(error).toBeInstanceOf(ApiError);
    if (!(error instanceof ApiError)) throw error;
    expect(error.status).toBe(404);
    expect(error.type).toBe("NotFoundError");
    expect(error.message).toBe("no such agent");
  });
});

describe("agents prompt sync client helpers", () => {
  const status: PromptSyncStatus = {
    linked: true,
    local_version_id: "av1",
    revision: "rev-1",
    error: null,
    templates: {
      instructions: {
        variable_name: "valcore_agent_a1_instructions",
        state: "conflict",
        local_text: "local",
        base_text: "base",
        remote_text: "remote",
        remote_version: 3,
        base_remote_version: 2,
        error: null,
      },
      input_template: {
        variable_name: "valcore_agent_a1_input_template",
        state: "in_sync",
        local_text: "{q}",
        base_text: "{q}",
        remote_text: "{q}",
        remote_version: 1,
        base_remote_version: 1,
        error: null,
      },
    },
  };

  function mockFetch(body: unknown) {
    return vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => jsonResponse(body));
  }

  it("promptSyncStatus GETs /api/agents/{id}/prompt-sync and parses the body", async () => {
    const fetchMock = mockFetch(status);

    const result = await agents.promptSyncStatus("a1");

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1/prompt-sync");
    expect(init?.method ?? "GET").toBe("GET");
    expect(init?.body).toBeUndefined();
    expect(result).toEqual(status);
  });

  it("promptSyncLink POSTs {initial, expected_revision} to /link", async () => {
    const fetchMock = mockFetch(status);

    const result = await agents.promptSyncLink("a1", {
      initial: "local",
      expected: "rev-0",
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1/prompt-sync/link");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual({
      initial: "local",
      expected_revision: "rev-0",
    });
    expect(result).toEqual(status);
  });

  it("promptSyncPull POSTs fields and expected_revision to /pull", async () => {
    const pulled: PromptSyncPullResult = { ...status, active_version_id: "av2" };
    const fetchMock = mockFetch(pulled);

    const result = await agents.promptSyncPull("a1", {
      expected: "rev-1",
      fields: ["instructions"],
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1/prompt-sync/pull");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual({
      fields: ["instructions"],
      expected_revision: "rev-1",
    });
    expect(result).toEqual(pulled);
  });

  it("promptSyncPull omits fields when none are given", async () => {
    const fetchMock = mockFetch({ ...status, active_version_id: "av1" });

    await agents.promptSyncPull("a1", { expected: "rev-1" });

    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init?.body as string)).toEqual({
      expected_revision: "rev-1",
    });
  });

  it("promptSyncPush POSTs fields and expected_revision to /push", async () => {
    const fetchMock = mockFetch(status);

    const result = await agents.promptSyncPush("a1", {
      expected: "rev-1",
      fields: ["input_template", "instructions"],
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1/prompt-sync/push");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual({
      fields: ["input_template", "instructions"],
      expected_revision: "rev-1",
    });
    expect(result).toEqual(status);
  });

  it("promptSyncPush omits fields when none are given", async () => {
    const fetchMock = mockFetch(status);

    await agents.promptSyncPush("a1", { expected: "rev-1" });

    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init?.body as string)).toEqual({
      expected_revision: "rev-1",
    });
  });

  it("promptSyncResolve POSTs fields, choice, and expected_revision to /resolve", async () => {
    const fetchMock = mockFetch(status);

    const result = await agents.promptSyncResolve("a1", {
      expected: "rev-1",
      fields: ["instructions"],
      choice: "remote",
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1/prompt-sync/resolve");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual({
      fields: ["instructions"],
      choice: "remote",
      expected_revision: "rev-1",
    });
    expect(result).toEqual(status);
  });

  it("promptSyncUnlink DELETEs /api/agents/{id}/prompt-sync with expected_revision", async () => {
    const unlinked: PromptSyncStatus = { ...status, linked: false };
    const fetchMock = mockFetch(unlinked);

    const result = await agents.promptSyncUnlink("a1", { expected: "rev-1" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/agents/a1/prompt-sync");
    expect(init?.method).toBe("DELETE");
    expect(JSON.parse(init?.body as string)).toEqual({
      expected_revision: "rev-1",
    });
    expect(result).toEqual(unlinked);
  });

  it("never sends a Logfire key in any mutation body", async () => {
    const fetchMock = mockFetch(status);

    await agents.promptSyncLink("a1", { initial: "remote", expected: "r" });
    await agents.promptSyncUnlink("a1", { expected: "r" });

    for (const [, init] of fetchMock.mock.calls) {
      expect(String(init?.body)).not.toMatch(/key|token|fingerprint/i);
    }
  });

  it("surfaces a stale-revision conflict as an ApiError", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { type: "SyncConflictError", message: "revision changed" } },
        { status: 409 },
      ),
    );

    await expect(
      agents.promptSyncPush("a1", { expected: "stale" }),
    ).rejects.toMatchObject({
      status: 409,
      type: "SyncConflictError",
      message: "revision changed",
    });
  });
});
