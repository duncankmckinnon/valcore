// The single place the SPA talks to the API. Every request goes through `api<T>`,
// which parses the uniform `{error:{type,message}}` envelope and throws `ApiError`.

import type {
  AgentCreate,
  AgentDetail,
  AgentDraft,
  AgentSpecExport,
  AgentSpecImport,
  AgentSummary,
  AgentUpdate,
  AgentVersion,
  AgentVersionCreate,
  AgentVersionUpdate,
  PromptSyncFieldsRequest,
  PromptSyncLinkRequest,
  PromptSyncPullResult,
  PromptSyncResolveRequest,
  PromptSyncRevision,
  PromptSyncStatus,
  Annotation,
  AnnotationPut,
  AnnotationRowsPage,
  Dataset,
  DatasetCreated,
  DatasetGenerateFromVersion,
  DatasetGeneration,
  DatasetHostedFetch,
  DatasetLogfirePull,
  DatasetFromLogfire,
  DatasetFromLogfireHosted,
  DatasetSummary,
  HostedDatasetSummary,
  DatasetRow,
  DatasetStats,
  DatasetUpdate,
  Derivation,
  DerivationSave,
  DerivedRowsPage,
  Evaluator,
  EvaluatorUpdate,
  EvaluatorVersion,
  ExportFilesResponse,
  ExportFormat,
  ExportLayout,
  ExportResponse,
  FrontendTelemetryConfig,
  GeneratedConfig,
  LabelMix,
  LabelSet,
  LabelSetCreate,
  LabelSetProgress,
  LabelSetUpdate,
  LogfirePushResult,
  LabelSchema,
  Overview,
  ProjectCreate,
  ProjectDeleteResult,
  ProjectsList,
  ProjectSummary,
  ProjectUpdate,
  RefinedConfig,
  RowDataUpdate,
  RowsGenerate,
  RowsLogfirePull,
  RowsPage,
  CompareOut,
  ResultsPage,
  Run,
  RunCoverage,
  RunStreamEvent,
  SetupKeysIn,
  SetupStatus,
  TrialRequest,
  TrialResult,
} from "./types";

export class ApiError extends Error {
  type: string;
  status: number;
  detail: Record<string, unknown> | null;

  constructor(
    message: string,
    type: string,
    status: number,
    detail: Record<string, unknown> | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.type = type;
    this.status = status;
    this.detail = detail;
  }
}

async function parseError(response: Response): Promise<ApiError> {
  let type = "Error";
  let message =
    response.statusText || `Request failed with status ${response.status}`;
  let detail: Record<string, unknown> | null = null;
  try {
    const body = await response.json();
    if (body && typeof body === "object" && body.error) {
      type = body.error.type ?? type;
      message = body.error.message ?? message;
      detail = body.error.detail ?? null;
    }
  } catch {
    // Non-JSON error body (e.g. an HTML 500 page); fall back to the status text.
  }
  return new ApiError(message, type, response.status, detail);
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (
    init?.body !== undefined &&
    !(init.body instanceof FormData) &&
    !headers.has("Content-Type")
  ) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(path, { ...init, headers });
  if (!response.ok) {
    throw await parseError(response);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  const contentType = response.headers.get("Content-Type") ?? "";
  if (contentType.includes("application/json")) {
    return (await response.json()) as T;
  }
  return (await response.text()) as T;
}

function jsonBody(data: unknown): RequestInit {
  return { body: JSON.stringify(data) };
}

export const evaluators = {
  list: () => api<Evaluator[]>("/api/evaluators"),
  get: (id: string) => api<Evaluator>(`/api/evaluators/${id}`),
  create: (data: { name: string; description?: string }) =>
    api<Evaluator>("/api/evaluators", { method: "POST", ...jsonBody(data) }),
  update: (id: string, data: EvaluatorUpdate) =>
    api<Evaluator>(`/api/evaluators/${id}`, {
      method: "PATCH",
      ...jsonBody(data),
    }),
  remove: (id: string) =>
    api<void>(`/api/evaluators/${id}`, { method: "DELETE" }),
  createVersion: (id: string, data: Partial<EvaluatorVersion>) =>
    api<EvaluatorVersion>(`/api/evaluators/${id}/versions`, {
      method: "POST",
      ...jsonBody(data),
    }),
  // The version routes are keyed by version id alone; there is no evaluator-id
  // segment. `id` is kept only so existing callers keep their arity.
  updateVersion: (
    _id: string,
    versionId: string,
    data: Partial<EvaluatorVersion>,
  ) =>
    api<EvaluatorVersion>(`/api/evaluators/versions/${versionId}`, {
      method: "PATCH",
      ...jsonBody(data),
    }),
  copyVersion: (_id: string, versionId: string) =>
    api<EvaluatorVersion>(`/api/evaluators/versions/${versionId}/copy`, {
      method: "POST",
    }),
  deleteVersion: (_id: string, versionId: string) =>
    api<void>(`/api/evaluators/versions/${versionId}`, { method: "DELETE" }),
  generate: (data: {
    criteria: string;
    columns?: string[];
    model?: string;
    dataset_id?: string;
    agent_version_id?: string;
    input_contract?: "columns" | "invocation";
    input_mode?: "input_output" | "output";
    // Picks which of the dataset's label sets supplies the score space; omit when the
    // dataset has exactly one (used automatically) or zero (no score space is seeded).
    label_set_id?: string;
    column_notes?: Record<string, string>;
    // Prescribes the score space instead of inheriting the dataset's. Sending one makes the
    // evaluator EVAL-only against that dataset, since validation compares the label sets.
    label_schema?: LabelSchema;
  }) =>
    api<GeneratedConfig>("/api/evaluators/generate", {
      method: "POST",
      ...jsonBody(data),
    }),
  refine: (data: {
    config: GeneratedConfig;
    instruction: string;
    model?: string;
  }) =>
    api<RefinedConfig>("/api/evaluators/refine", {
      method: "POST",
      ...jsonBody(data),
    }),
  exportScript: async (_id: string, versionId: string) => {
    const response = await api<ExportResponse>(
      `/api/evaluators/versions/${versionId}/export`,
    );
    return response.source;
  },
  // "code" is the single-file Python script and carries no layout param; only the
  // JSON package distinguishes bundled from split via `split`.
  exportFiles: async (
    versionId: string,
    format: ExportFormat,
    layout: ExportLayout,
  ) => {
    const base = `/api/evaluators/versions/${versionId}`;
    const path =
      format === "code"
        ? `${base}/export.py`
        : `${base}/export.json?split=${layout === "split" ? "true" : "false"}`;
    const response = await api<ExportFilesResponse>(path);
    return response.files;
  },
};

export const datasets = {
  list: () => api<DatasetSummary[]>("/api/datasets"),
  get: (id: string) => api<Dataset>(`/api/datasets/${id}`),
  create: (data: {
    name: string;
    description?: string;
    columns: string[];
    label_schema?: LabelSchema;
  }) => api<Dataset>("/api/datasets", { method: "POST", ...jsonBody(data) }),
  update: (id: string, data: DatasetUpdate) =>
    api<Dataset>(`/api/datasets/${id}`, { method: "PATCH", ...jsonBody(data) }),
  remove: (id: string) =>
    api<void>(`/api/datasets/${id}`, { method: "DELETE" }),
  addRows: (id: string, rows: Record<string, unknown>[]) =>
    api<DatasetRow[]>(`/api/datasets/${id}/rows`, {
      method: "POST",
      ...jsonBody({ rows }),
    }),
  deleteRow: (rowId: string) =>
    api<void>(`/api/datasets/rows/${rowId}`, { method: "DELETE" }),
  upload: (form: FormData) =>
    api<DatasetCreated>("/api/datasets/upload", { method: "POST", body: form }),
  generate: (data: {
    name: string;
    description?: string;
    columns: string[];
    column_notes?: Record<string, string>;
    label_schema: LabelSchema;
    instructions?: string;
    label_mix?: LabelMix;
    count: number;
  }) =>
    api<DatasetCreated>("/api/datasets/generate", {
      method: "POST",
      ...jsonBody(data),
    }),
  generateFromVersion: (data: DatasetGenerateFromVersion) =>
    api<DatasetCreated>("/api/datasets/generate-from-version", {
      method: "POST",
      ...jsonBody(data),
    }),
  fromLogfire: (data: DatasetFromLogfire) =>
    api<DatasetCreated>("/api/datasets/from-logfire", {
      method: "POST",
      ...jsonBody(data),
    }),
  listLogfireHosted: () =>
    api<HostedDatasetSummary[]>("/api/datasets/logfire-hosted"),
  fromLogfireHosted: (data: DatasetFromLogfireHosted) =>
    api<DatasetCreated>("/api/datasets/from-logfire-hosted", {
      method: "POST",
      ...jsonBody(data),
    }),
  logfirePull: (id: string) =>
    api<DatasetLogfirePull | null>(`/api/datasets/${id}/logfire-pull`),
  pullMoreFromLogfire: (id: string, data: RowsLogfirePull = {}) =>
    api<DatasetRow[]>(`/api/datasets/${id}/logfire-pull`, {
      method: "POST",
      ...jsonBody(data),
    }),
  hostedFetch: (id: string) =>
    api<DatasetHostedFetch | null>(`/api/datasets/${id}/hosted-fetch`),
  pullMoreFromLogfireHosted: (id: string) =>
    api<DatasetRow[]>(`/api/datasets/${id}/hosted-fetch`, { method: "POST" }),
  // Null for a dataset that was uploaded or created blank rather than generated.
  generation: (id: string) =>
    api<DatasetGeneration | null>(`/api/datasets/${id}/generation`),
  generateRows: (id: string, data: RowsGenerate) =>
    api<DatasetRow[]>(`/api/datasets/${id}/generate-rows`, {
      method: "POST",
      ...jsonBody(data),
    }),
  rows: (id: string, params?: { limit?: number; offset?: number }) => {
    const query = new URLSearchParams();
    if (params?.limit !== undefined) query.set("limit", String(params.limit));
    if (params?.offset !== undefined)
      query.set("offset", String(params.offset));
    const suffix = query.toString();
    return api<RowsPage>(
      `/api/datasets/${id}/rows${suffix ? `?${suffix}` : ""}`,
    );
  },
  // The API patches a row's own data by row id alone; there is no dataset-id path
  // segment, and it never touches annotations (those go through the `annotations` group).
  patchRowData: (rowId: string, data: RowDataUpdate) =>
    api<DatasetRow>(`/api/datasets/rows/${rowId}`, {
      method: "PATCH",
      ...jsonBody(data),
    }),
  stats: (id: string) => api<DatasetStats>(`/api/datasets/${id}/stats`),
  // "code" emits the Python module with no query params; "json" threads an optional
  // `version_id` (omitted entirely when absent) and the `split` layout flag.
  exportFiles: async (
    id: string,
    format: ExportFormat,
    opts: { versionId?: string; layout: ExportLayout },
  ) => {
    let path = `/api/datasets/${id}/export.py`;
    if (format === "json") {
      const query = new URLSearchParams();
      if (opts.versionId !== undefined) query.set("version_id", opts.versionId);
      query.set("split", opts.layout === "split" ? "true" : "false");
      path = `/api/datasets/${id}/export.json?${query.toString()}`;
    }
    const response = await api<ExportFilesResponse>(path);
    return response.files;
  },
  logfirePush: (
    id: string,
    body: { name?: string; description?: string } = {},
  ) =>
    api<LogfirePushResult>(`/api/datasets/${id}/logfire/push`, {
      method: "POST",
      ...jsonBody(body),
    }),
};

export const agents = {
  list: () => api<AgentSummary[]>("/api/agents"),
  create: (data: AgentCreate) =>
    api<AgentSummary>("/api/agents", { method: "POST", ...jsonBody(data) }),
  get: (id: string) => api<AgentDetail>(`/api/agents/${id}`),
  update: (id: string, data: AgentUpdate) =>
    api<AgentSummary>(`/api/agents/${id}`, {
      method: "PATCH",
      ...jsonBody(data),
    }),
  remove: (id: string) => api<void>(`/api/agents/${id}`, { method: "DELETE" }),

  promptSyncStatus: (id: string) =>
    api<PromptSyncStatus>(`/api/agents/${id}/prompt-sync`),
  promptSyncLink: (id: string, data: PromptSyncLinkRequest) =>
    api<PromptSyncStatus>(`/api/agents/${id}/prompt-sync/link`, {
      method: "POST",
      ...jsonBody({ initial: data.initial, expected_revision: data.expected }),
    }),
  promptSyncPull: (id: string, data: PromptSyncFieldsRequest) =>
    api<PromptSyncPullResult>(`/api/agents/${id}/prompt-sync/pull`, {
      method: "POST",
      ...jsonBody({
        ...(data.fields !== undefined ? { fields: data.fields } : {}),
        expected_revision: data.expected,
      }),
    }),
  promptSyncPush: (id: string, data: PromptSyncFieldsRequest) =>
    api<PromptSyncStatus>(`/api/agents/${id}/prompt-sync/push`, {
      method: "POST",
      ...jsonBody({
        ...(data.fields !== undefined ? { fields: data.fields } : {}),
        expected_revision: data.expected,
      }),
    }),
  promptSyncResolve: (id: string, data: PromptSyncResolveRequest) =>
    api<PromptSyncStatus>(`/api/agents/${id}/prompt-sync/resolve`, {
      method: "POST",
      ...jsonBody({
        fields: data.fields,
        choice: data.choice,
        expected_revision: data.expected,
      }),
    }),
  promptSyncUnlink: (id: string, data: PromptSyncRevision) =>
    api<PromptSyncStatus>(`/api/agents/${id}/prompt-sync`, {
      method: "DELETE",
      ...jsonBody({ expected_revision: data.expected }),
    }),

  listVersions: (id: string) =>
    api<AgentVersion[]>(`/api/agents/${id}/versions`),
  createVersion: (id: string, data: AgentVersionCreate) =>
    api<AgentVersion>(`/api/agents/${id}/versions`, {
      method: "POST",
      ...jsonBody(data),
    }),
  updateVersion: (vid: string, data: AgentVersionUpdate) =>
    api<AgentVersion>(`/api/agents/versions/${vid}`, {
      method: "PATCH",
      ...jsonBody(data),
    }),
  freezeVersion: (vid: string) =>
    api<AgentVersion>(`/api/agents/versions/${vid}/freeze`, { method: "POST" }),
  copyVersion: (vid: string, version_name: string) =>
    api<AgentVersion>(`/api/agents/versions/${vid}/copy`, {
      method: "POST",
      ...jsonBody({ version_name }),
    }),
  removeVersion: (vid: string) =>
    api<void>(`/api/agents/versions/${vid}`, { method: "DELETE" }),

  exportVersion: (vid: string) =>
    api<AgentSpecExport>(`/api/agents/versions/${vid}/export`),
  importSpec: (content: string, format: "yaml" | "json") =>
    api<AgentSpecImport>("/api/agents/import", {
      method: "POST",
      ...jsonBody({ content, format }),
    }),
  generate: (data: { prompt: string }) =>
    api<AgentDraft>("/api/agents/generate", {
      method: "POST",
      ...jsonBody(data),
    }),

  trial: (vid: string, data: TrialRequest) =>
    api<TrialResult>(`/api/agents/versions/${vid}/trial`, {
      method: "POST",
      ...jsonBody(data),
    }),
  saveDerivation: (vid: string, data: DerivationSave) =>
    api<Derivation>(`/api/agents/versions/${vid}/derivations`, {
      method: "POST",
      ...jsonBody(data),
    }),
  acceptDerivation: (id: string) =>
    api<Derivation>(`/api/agents/derivations/${id}/save`, {
      method: "POST",
    }),
  deleteDerivation: (id: string) =>
    api<void>(`/api/agents/derivations/${id}`, { method: "DELETE" }),
  listDerivations: (params: {
    datasetId?: string;
    agentVersionId?: string;
    includeStaged?: boolean;
  }) => {
    const q = new URLSearchParams();
    if (params.datasetId) q.set("dataset_id", params.datasetId);
    if (params.agentVersionId) q.set("agent_version_id", params.agentVersionId);
    if (params.includeStaged) q.set("include_staged", "true");
    const qs = q.toString();
    return api<Derivation[]>(`/api/agents/derivations${qs ? `?${qs}` : ""}`);
  },
  derivedRows: (derivationId: string) =>
    api<DerivedRowsPage>(`/api/agents/derivations/${derivationId}/rows`),
};

export const labelSets = {
  list: (datasetId: string) =>
    api<LabelSetProgress[]>(`/api/datasets/${datasetId}/label-sets`),
  create: (datasetId: string, data: LabelSetCreate) =>
    api<LabelSet>(`/api/datasets/${datasetId}/label-sets`, {
      method: "POST",
      ...jsonBody(data),
    }),
  get: (id: string) => api<LabelSet>(`/api/label-sets/${id}`),
  update: (id: string, data: LabelSetUpdate) =>
    api<LabelSet>(`/api/label-sets/${id}`, {
      method: "PATCH",
      ...jsonBody(data),
    }),
  remove: (id: string) =>
    api<void>(`/api/label-sets/${id}`, { method: "DELETE" }),
  rows: (id: string, params?: { limit?: number; offset?: number }) => {
    const query = new URLSearchParams();
    if (params?.limit !== undefined) query.set("limit", String(params.limit));
    if (params?.offset !== undefined)
      query.set("offset", String(params.offset));
    const suffix = query.toString();
    return api<AnnotationRowsPage>(
      `/api/label-sets/${id}/rows${suffix ? `?${suffix}` : ""}`,
    );
  },
};

export const annotations = {
  get: (labelSetId: string, rowId: string) =>
    api<Annotation | null>(
      `/api/label-sets/${labelSetId}/rows/${rowId}/annotation`,
    ),
  put: (labelSetId: string, rowId: string, data: AnnotationPut) =>
    api<Annotation>(`/api/label-sets/${labelSetId}/rows/${rowId}/annotation`, {
      method: "PUT",
      ...jsonBody(data),
    }),
  remove: (labelSetId: string, rowId: string) =>
    api<void>(`/api/label-sets/${labelSetId}/rows/${rowId}/annotation`, {
      method: "DELETE",
    }),
  accept: (labelSetId: string, rowId: string) =>
    api<Annotation>(
      `/api/label-sets/${labelSetId}/rows/${rowId}/annotation/accept`,
      {
        method: "POST",
      },
    ),
};

export const overview = {
  get: () => api<Overview>("/api/overview"),
};

export const projects = {
  list: () => api<ProjectsList>("/api/projects"),
  get: (slug: string) => api<ProjectSummary>(`/api/projects/${encodeURIComponent(slug)}`),
  create: (data: ProjectCreate) =>
    api<ProjectSummary>("/api/projects", { method: "POST", ...jsonBody(data) }),
  update: (slug: string, data: ProjectUpdate) =>
    api<ProjectSummary>(`/api/projects/${encodeURIComponent(slug)}`, {
      method: "PATCH",
      ...jsonBody(data),
    }),
  activate: (slug: string) =>
    api<ProjectSummary>(`/api/projects/${encodeURIComponent(slug)}/activate`, {
      method: "POST",
    }),
  remove: (slug: string) =>
    api<ProjectDeleteResult>(`/api/projects/${encodeURIComponent(slug)}`, {
      method: "DELETE",
    }),
};

export const setup = {
  get: (project?: string) =>
    api<SetupStatus>(
      project ? `/api/setup?project=${encodeURIComponent(project)}` : "/api/setup",
    ),
  save: (body: SetupKeysIn) =>
    api<SetupStatus>("/api/setup", { method: "POST", ...jsonBody(body) }),
  frontendTelemetry: (project?: string) =>
    api<FrontendTelemetryConfig>(
      project
        ? `/api/setup/frontend-telemetry?project=${encodeURIComponent(project)}`
        : "/api/setup/frontend-telemetry",
    ),
};

export const runs = {
  list: () => api<Run[]>("/api/runs"),
  get: (id: string) => api<Run>(`/api/runs/${id}`),
  create: (data: {
    kind: string;
    version_id: string;
    dataset_id: string;
    derivation_id?: string;
    evaluator_version_ids?: string[];
    invocation_mapping?: import("./types").InvocationMapping;
    concurrency?: number;
    // Engine, not kind: drives pydantic-evals so the run lands in Logfire's experiments
    // view. Cannot be cancelled, since `Dataset.evaluate` has no cancellation.
    experiment?: boolean;
  }) => api<Run>("/api/runs", { method: "POST", ...jsonBody(data) }),
  results: (
    id: string,
    params?: {
      only_disagreements?: boolean;
      only_errors?: boolean;
      limit?: number;
      offset?: number;
    },
  ) => {
    const query = new URLSearchParams();
    if (params?.only_disagreements) query.set("only_disagreements", "true");
    if (params?.only_errors) query.set("only_errors", "true");
    if (params?.limit !== undefined) query.set("limit", String(params.limit));
    if (params?.offset !== undefined)
      query.set("offset", String(params.offset));
    const suffix = query.toString();
    return api<ResultsPage>(
      `/api/runs/${id}/results${suffix ? `?${suffix}` : ""}`,
    );
  },
  cancel: (id: string) =>
    api<Run>(`/api/runs/${id}/cancel`, { method: "POST" }),
  retryFailed: (id: string) =>
    api<Run>(`/api/runs/${id}/retry-failed`, { method: "POST" }),
  compare: (a: string, b: string) =>
    api<CompareOut>(
      `/api/runs/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`,
    ),
  coverage: (datasetId: string, versionId: string) =>
    api<RunCoverage>(
      `/api/runs/coverage?dataset_id=${encodeURIComponent(datasetId)}&version_id=${encodeURIComponent(versionId)}`,
    ),
  // The API streams *named* SSE events (`status`, `started`, `row`, `finished`, ...),
  // so we attach a listener per name and fold the event name into the payload as
  // `type`. `onmessage` alone would silently miss every named event.
  streamEvents: (
    runId: string,
    onEvent: (event: RunStreamEvent) => void,
  ): (() => void) => {
    const source = new EventSource(`/api/runs/${runId}/events`);
    const types: RunStreamEvent["type"][] = [
      "status",
      "started",
      "row",
      "progress",
      "finished",
      "error",
    ];
    for (const type of types) {
      source.addEventListener(type, (message) => {
        try {
          const payload = JSON.parse((message as MessageEvent).data);
          onEvent({ type, ...payload });
        } catch {
          // Ignore malformed SSE payloads rather than tearing down the stream.
        }
      });
    }
    return () => source.close();
  },
};
