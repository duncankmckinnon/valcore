// Settings: the one place keys, projects, and credential storage are managed in the UI.
// GET never returns secret values — only whether each credential is set (and optional env:VAR
// reference name) — so a set field shows a mask, an unset field is empty, and typing always uses
// a password input. Save writes atomically via POST /api/setup.

import { useCallback, useEffect, useMemo, useState } from "react";
import { setup } from "../api/client";
import type {
  ClearName,
  ProjectSummary,
  SecretBackend,
  SetupKey,
  SetupKeyName,
  SetupKeysIn,
  SetupStatus,
} from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { useProjects } from "../components/ProjectContext";
import { Button, ConfirmDialog, ErrorBanner, Modal, Select, Spinner } from "../components/ui";

const MASK = "••••••••";

type Drafts = Partial<Record<SetupKeyName, string>>;

function keyByName(status: SetupStatus, name: SetupKeyName): SetupKey | undefined {
  return status.keys.find((key) => key.name === name);
}

function displayedValue(item: SetupKey, drafts: Drafts, dirty: Set<SetupKeyName>): string {
  if (dirty.has(item.name)) return drafts[item.name] ?? "";
  return item.set ? MASK : "";
}

export default function SettingsPage(): JSX.Element {
  const {
    projects,
    activeProject,
    projectEpoch,
    refreshProjects,
    switchProject,
    createProject,
    updateProject,
    deleteProject,
  } = useProjects();

  const [status, setStatus] = useState<SetupStatus | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);

  const [drafts, setDrafts] = useState<Drafts>({});
  const [dirty, setDirty] = useState<Set<SetupKeyName>>(new Set());
  const [cleared, setCleared] = useState<Set<SetupKeyName>>(new Set());
  const [sameReadWrite, setSameReadWrite] = useState(false);

  const [localCliDraft, setLocalCliDraft] = useState<string | null>(null);
  const [localCliDirty, setLocalCliDirty] = useState(false);
  const [showGatewayKey, setShowGatewayKey] = useState(false);

  const [projectGwDraft, setProjectGwDraft] = useState("");
  const [projectGwDirty, setProjectGwDirty] = useState(false);
  const [projectGwCleared, setProjectGwCleared] = useState(false);

  const [secretBackend, setSecretBackend] = useState<SecretBackend>("file");
  const [secretBackendDirty, setSecretBackendDirty] = useState(false);

  const [frontendTraceUrl, setFrontendTraceUrl] = useState("");
  const [frontendTraceUrlDirty, setFrontendTraceUrlDirty] = useState(false);
  const [frontendToken, setFrontendToken] = useState("");
  const [frontendTokenDirty, setFrontendTokenDirty] = useState(false);
  const [sessionReplay, setSessionReplay] = useState(false);
  const [sessionReplayDirty, setSessionReplayDirty] = useState(false);

  // Project management modal/dialog state
  const [creatingProject, setCreatingProject] = useState(false);
  const [newProjName, setNewProjName] = useState("");
  const [newProjDesc, setNewProjDesc] = useState("");
  const [projBusy, setProjBusy] = useState(false);
  const [projError, setProjError] = useState<unknown>(null);
  const [editingProject, setEditingProject] = useState<ProjectSummary | null>(null);
  const [editProjName, setEditProjName] = useState("");
  const [editProjDesc, setEditProjDesc] = useState("");
  const [deletingProject, setDeletingProject] = useState<ProjectSummary | null>(null);

  const applyLoadedStatus = useCallback((result: SetupStatus) => {
    setStatus(result);
    setError(null);
    setDrafts({});
    setDirty(new Set());
    setCleared(new Set());
    setLocalCliDraft(result.local_cli_default);
    setLocalCliDirty(false);
    setShowGatewayKey(keyByName(result, "gateway_api_key")?.set ?? false);
    setProjectGwDraft("");
    setProjectGwDirty(false);
    setProjectGwCleared(false);
    setSecretBackend(result.secret_backend ?? "file");
    setSecretBackendDirty(false);
    setFrontendTraceUrl(result.logfire_frontend.trace_url ?? "");
    setFrontendTraceUrlDirty(false);
    setFrontendToken("");
    setFrontendTokenDirty(false);
    setSessionReplay(result.logfire_frontend.session_replay);
    setSessionReplayDirty(false);
  }, []);

  const load = useCallback(() => {
    setLoading(true);
    setup
      .get()
      .then(applyLoadedStatus)
      .catch(setError)
      .finally(() => setLoading(false));
  }, [applyLoadedStatus]);

  useEffect(() => {
    load();
  }, [load, activeProject, projectEpoch]);

  const canSave =
    dirty.size > 0 ||
    cleared.size > 0 ||
    localCliDirty ||
    projectGwDirty ||
    projectGwCleared ||
    secretBackendDirty ||
    frontendTraceUrlDirty ||
    frontendTokenDirty ||
    sessionReplayDirty;

  const payload = useMemo((): SetupKeysIn | null => {
    if (!canSave) return null;
    const body: SetupKeysIn = {};
    const clear: ClearName[] = [];
    for (const name of dirty) {
      const value = (drafts[name] ?? "").trim();
      if (value === "" || value === MASK) {
        if (cleared.has(name) || status?.keys.find((key) => key.name === name)?.set) {
          clear.push(name);
        }
        continue;
      }
      body[name] = value;
    }
    for (const name of cleared) {
      if (body[name] === undefined && !clear.includes(name)) {
        clear.push(name);
      }
    }
    if (sameReadWrite && body.logfire_read_key) {
      body.logfire_write_key = body.logfire_read_key;
    }
    if (projectGwCleared) {
      clear.push("project_gateway_api_key");
    } else if (projectGwDirty) {
      const value = projectGwDraft.trim();
      if (value === "" || value === MASK) {
        if (status?.project_gateway_override) clear.push("project_gateway_api_key");
      } else {
        body.project_gateway_api_key = value;
      }
    }
    if (secretBackendDirty) {
      body.secret_backend = secretBackend;
    }
    if (localCliDirty) {
      if (localCliDraft === null) {
        clear.push("local_cli_default");
      } else {
        body.local_cli_default = localCliDraft;
      }
    }
    if (frontendTraceUrlDirty) {
      const value = frontendTraceUrl.trim();
      if (value === "") {
        if (status?.logfire_frontend.trace_url !== null) {
          clear.push("logfire_frontend_trace_url");
        }
      } else {
        body.logfire_frontend_trace_url = value;
      }
    }
    if (frontendTokenDirty) {
      const value = frontendToken.trim();
      if (value === "" || value === MASK) {
        if (status?.logfire_frontend.token_set) clear.push("logfire_frontend_token");
      } else {
        body.logfire_frontend_token = value;
      }
    }
    if (sessionReplayDirty) body.logfire_session_replay = sessionReplay;
    if (clear.length > 0) body.clear = clear;
    return body;
  }, [
    canSave,
    cleared,
    dirty,
    drafts,
    sameReadWrite,
    status,
    projectGwCleared,
    projectGwDirty,
    projectGwDraft,
    secretBackendDirty,
    secretBackend,
    localCliDirty,
    localCliDraft,
    frontendTraceUrlDirty,
    frontendTraceUrl,
    frontendTokenDirty,
    frontendToken,
    sessionReplayDirty,
    sessionReplay,
  ]);

  function setDraft(name: SetupKeyName, raw: string, item: SetupKey) {
    let next = raw;
    if (!dirty.has(name) && item.set && raw.startsWith(MASK)) {
      next = raw.slice(MASK.length);
    }
    setDrafts((current) => ({ ...current, [name]: next }));
    setDirty((current) => new Set(current).add(name));
    setCleared((current) => {
      const nextCleared = new Set(current);
      nextCleared.delete(name);
      return nextCleared;
    });
  }

  function clearKey(name: SetupKeyName) {
    setDrafts((current) => ({ ...current, [name]: "" }));
    setDirty((current) => new Set(current).add(name));
    setCleared((current) => new Set(current).add(name));
  }

  async function save() {
    if (payload === null) return;
    setSaving(true);
    setError(null);
    try {
      const result = await setup.save(payload);
      applyLoadedStatus(result);
      void refreshProjects();
    } catch (err) {
      setError(err);
    } finally {
      setSaving(false);
    }
  }

  async function handleCreateProject() {
    if (newProjName.trim() === "") return;
    setProjBusy(true);
    setProjError(null);
    try {
      await createProject({
        name: newProjName.trim(),
        description: newProjDesc.trim(),
        activate: true,
      });
      setCreatingProject(false);
      setNewProjName("");
      setNewProjDesc("");
    } catch (err) {
      setProjError(err);
    } finally {
      setProjBusy(false);
    }
  }

  async function handleUpdateProject() {
    if (!editingProject || editProjName.trim() === "") return;
    setProjBusy(true);
    setProjError(null);
    try {
      await updateProject(editingProject.slug, {
        name: editProjName.trim(),
        description: editProjDesc.trim(),
      });
      setEditingProject(null);
      load();
    } catch (err) {
      setProjError(err);
    } finally {
      setProjBusy(false);
    }
  }

  async function handleDeleteProject() {
    if (!deletingProject) return;
    setProjBusy(true);
    setProjError(null);
    try {
      await deleteProject(deletingProject.slug);
      setDeletingProject(null);
    } catch (err) {
      setProjError(err);
    } finally {
      setProjBusy(false);
    }
  }

  if (error && status === null && !loading) {
    return (
      <section>
        <PageHeader title="Settings" />
        <ErrorBanner error={error} />
      </section>
    );
  }

  if (status === null) {
    return (
      <section>
        <PageHeader title="Settings" />
        <Spinner />
      </section>
    );
  }

  const gatewayItem = keyByName(status, "gateway_api_key");
  const writeItem = keyByName(status, "logfire_write_key");
  const visibleKeys = status.keys.filter((key) => {
    if (key.name === "gateway_api_key") return false;
    if (sameReadWrite && key.name === "logfire_write_key") return false;
    return true;
  });
  const projectLabel = status.project_name ?? "Default";
  const keyringAvailable = status.keyring_available ?? false;

  return (
    <section data-logfire-block>
      <PageHeader
        title="Settings"
        description="Manage workspace projects, secret storage, and API keys. Secret values are never sent back to the browser — a set key shows as masked until you replace it."
      />
      <ErrorBanner error={error} onDismiss={() => setError(null)} />

      <div className="model-selection-box">
        <div className="settings-key-heading">
          <h3>Projects</h3>
          <Button
            variant="secondary"
            type="button"
            onClick={() => {
              setProjError(null);
              setCreatingProject(true);
            }}
          >
            New project
          </Button>
        </div>
        <p className="settings-explanation">
          Each project isolates its own datasets, evaluators, agents, runs, and Logfire
          credentials. Active project: <strong>{projectLabel}</strong>.
        </p>
        <ul className="settings-project-list">
          {projects.map((proj) => (
            <li key={proj.slug} className="settings-project-item">
              <div className="settings-project-meta">
                <strong>{proj.name}</strong> <code>{proj.slug}</code>
                {proj.active && <span className="badge badge-success">Active</span>}
                {proj.description && (
                  <p className="settings-explanation">{proj.description}</p>
                )}
              </div>
              <div className="settings-project-actions">
                {!proj.active && (
                  <Button
                    variant="secondary"
                    type="button"
                    onClick={() => void switchProject(proj.slug)}
                  >
                    Switch
                  </Button>
                )}
                <Button
                  variant="secondary"
                  type="button"
                  onClick={() => {
                    setProjError(null);
                    setEditProjName(proj.name);
                    setEditProjDesc(proj.description);
                    setEditingProject(proj);
                  }}
                >
                  Edit
                </Button>
                {proj.slug !== "default" && (
                  <Button
                    variant="danger"
                    type="button"
                    onClick={() => {
                      setProjError(null);
                      setDeletingProject(proj);
                    }}
                  >
                    Delete
                  </Button>
                )}
              </div>
            </li>
          ))}
        </ul>
      </div>

      <div className="model-selection-box">
        <h3>Credential Storage &amp; Security</h3>
        <p className="settings-explanation">
          Non-secret settings live in <code>config.toml</code>. Raw secrets are stored separately
          either in <code>credentials.toml</code> (mode <code>0600</code>) or your OS Keychain.
          You can also paste <code>env:VAR_NAME</code> into any secret field to read from an
          environment variable dynamically without writing a raw secret to disk.
        </p>
        <div className="settings-radio-row">
          <label>
            <input
              type="radio"
              name="secret-backend"
              value="file"
              checked={secretBackend === "file"}
              onChange={() => {
                setSecretBackend("file");
                setSecretBackendDirty(true);
              }}
            />{" "}
            Private credentials file (<code>credentials.toml</code>, mode <code>0600</code>)
          </label>
          <label>
            <input
              type="radio"
              name="secret-backend"
              value="keyring"
              disabled={!keyringAvailable}
              checked={secretBackend === "keyring"}
              onChange={() => {
                setSecretBackend("keyring");
                setSecretBackendDirty(true);
              }}
            />{" "}
            OS Keychain (keyring)
            {!keyringAvailable && " — unavailable (install valcore[keyring])"}
          </label>
        </div>
      </div>

      <div className="model-selection-box">
        <h3>Model Selection</h3>
        <div className="model-selection-field">
          <label htmlFor="local-cli-select">Local CLI default</label>
          <Select
            id="local-cli-select"
            value={localCliDraft ?? ""}
            onChange={(event) => {
              setLocalCliDraft(event.target.value === "" ? null : event.target.value);
              setLocalCliDirty(true);
            }}
            options={[
              { value: "", label: "None (use the gateway)" },
              ...status.local_cli_options.map((name) => ({ value: name, label: name })),
            ]}
          />
          <p className="settings-explanation">
            Reuses an already-installed, already-authenticated CLI (<code>claude</code>,{" "}
            <code>codex</code>, or <code>cursor-agent</code>) on this machine instead of the
            gateway — no API key needed. Set once here; it becomes the default for every new
            evaluator and generation call going forward, and can still be overridden per
            evaluator version. Requires that CLI&apos;s binary on <code>PATH</code> and already
            logged in.
          </p>
        </div>
        <label className="model-selection-gateway-toggle">
          <input
            type="checkbox"
            checked={showGatewayKey}
            onChange={(event) => {
              const checked = event.target.checked;
              setShowGatewayKey(checked);
              if (checked) return;
              // The checkbox reads as an intent toggle, not just a visibility one: unchecking it
              // discards any pending gateway-key edit so Save can't POST a value whose input is
              // hidden and whose box is unchecked.
              setDrafts((current) => {
                const next = { ...current };
                delete next.gateway_api_key;
                return next;
              });
              setDirty((current) => {
                const next = new Set(current);
                next.delete("gateway_api_key");
                return next;
              });
              setCleared((current) => {
                const next = new Set(current);
                next.delete("gateway_api_key");
                return next;
              });
              setProjectGwDraft("");
              setProjectGwDirty(false);
              setProjectGwCleared(false);
            }}
          />
          Use Pydantic AI Gateway
        </label>
        {showGatewayKey && gatewayItem && (
          <>
            <div className="settings-key">
              <div className="settings-key-heading">
                <label className="settings-key-label" htmlFor={`key-${gatewayItem.name}`}>
                  {gatewayItem.label}
                </label>
                <span className="setup-key-required">Required for gateway models</span>
                <span>{gatewayItem.set ? "Set" : "Not set"}</span>
                {gatewayItem.env_ref && (
                  <code className="settings-env-ref">{gatewayItem.env_ref}</code>
                )}
              </div>
              <p className="settings-explanation">{gatewayItem.explanation}</p>
              {gatewayItem.from_env && (
                <p className="settings-from-env">
                  Currently set from the environment. Saving still writes the file, but the
                  environment variable wins until it is unset.
                </p>
              )}
              <div className="settings-key-row">
                <input
                  id={`key-${gatewayItem.name}`}
                  className="input"
                  type="password"
                  autoComplete="off"
                  spellCheck={false}
                  value={displayedValue(gatewayItem, drafts, dirty)}
                  placeholder={gatewayItem.set ? undefined : "Not set"}
                  onChange={(event) => setDraft(gatewayItem.name, event.target.value, gatewayItem)}
                />
                {gatewayItem.set && (
                  <Button
                    variant="secondary"
                    type="button"
                    onClick={() => clearKey(gatewayItem.name)}
                  >
                    Clear
                  </Button>
                )}
              </div>
            </div>

            <div className="settings-key">
              <div className="settings-key-heading">
                <label className="settings-key-label" htmlFor="key-project-gateway">
                  Project Gateway key override ({projectLabel})
                </label>
                <span className="setup-key-optional">Optional</span>
                <span>
                  {status.project_gateway_override ? "Override set" : "Inherits global key"}
                </span>
                {status.project_gateway_env_ref && (
                  <code className="settings-env-ref">{status.project_gateway_env_ref}</code>
                )}
              </div>
              <p className="settings-explanation">
                Override the global Pydantic AI Gateway key only for {projectLabel}. Leave blank to
                inherit the global key.
              </p>
              <div className="settings-key-row">
                <input
                  id="key-project-gateway"
                  className="input"
                  type="password"
                  autoComplete="off"
                  spellCheck={false}
                  value={
                    projectGwDirty
                      ? projectGwDraft
                      : status.project_gateway_override
                        ? MASK
                        : ""
                  }
                  placeholder={
                    status.project_gateway_override ? undefined : "Inheriting global key"
                  }
                  onChange={(event) => {
                    let value = event.target.value;
                    if (
                      !projectGwDirty &&
                      status.project_gateway_override &&
                      value.startsWith(MASK)
                    ) {
                      value = value.slice(MASK.length);
                    }
                    setProjectGwDraft(value);
                    setProjectGwDirty(true);
                    setProjectGwCleared(false);
                  }}
                />
                {status.project_gateway_override && (
                  <Button
                    variant="secondary"
                    type="button"
                    onClick={() => {
                      setProjectGwDraft("");
                      setProjectGwDirty(true);
                      setProjectGwCleared(true);
                    }}
                  >
                    Clear override
                  </Button>
                )}
              </div>
            </div>
          </>
        )}
      </div>

      <div className="model-selection-box">
        <h3>Logfire Credentials ({projectLabel})</h3>
        <ul className="settings-keys">
          {visibleKeys.map((item) => (
            <li key={item.name} className="settings-key">
              <div className="settings-key-heading">
                <label className="settings-key-label" htmlFor={`key-${item.name}`}>
                  {item.label}
                </label>
                <span className={item.required ? "setup-key-required" : "setup-key-optional"}>
                  {item.required ? "Required" : "Optional"}
                </span>
                <span>{item.set ? "Set" : "Not set"}</span>
                {item.env_ref && <code className="settings-env-ref">{item.env_ref}</code>}
              </div>
              <p className="settings-explanation">{item.explanation}</p>
              {item.from_env && (
                <p className="settings-from-env">
                  Currently set from the environment. Saving still writes the file, but the
                  environment variable wins until it is unset.
                </p>
              )}
              <div className="settings-key-row">
                <input
                  id={`key-${item.name}`}
                  className="input"
                  type="password"
                  autoComplete="off"
                  spellCheck={false}
                  value={displayedValue(item, drafts, dirty)}
                  placeholder={item.set ? undefined : "Not set"}
                  onChange={(event) => setDraft(item.name, event.target.value, item)}
                />
                {item.set && (
                  <Button variant="secondary" type="button" onClick={() => clearKey(item.name)}>
                    Clear
                  </Button>
                )}
              </div>
            </li>
          ))}
        </ul>
        {writeItem && (
          <label className="settings-same">
            <input
              type="checkbox"
              checked={sameReadWrite}
              onChange={(event) => setSameReadWrite(event.target.checked)}
            />
            Use the same key for read and write — paste once only when you sample traces
            from the valcore project itself.
          </label>
        )}
      </div>

      <div className="model-selection-box">
        <h3>Logfire Frontend Observability ({projectLabel})</h3>
        <p className="settings-explanation">
          Optional browser tracing uses the restricted public token generated under Logfire
          Project settings → Frontend applications. Do not paste a normal Logfire write token.
        </p>
        <div className="model-selection-field">
          <label htmlFor="logfire-frontend-trace-url">Frontend application trace URL</label>
          <input
            id="logfire-frontend-trace-url"
            className="input"
            type="url"
            autoComplete="off"
            spellCheck={false}
            value={frontendTraceUrl}
            placeholder="https://logfire-us.pydantic.dev/v1/traces"
            onChange={(event) => {
              setFrontendTraceUrl(event.target.value);
              setFrontendTraceUrlDirty(true);
            }}
          />
        </div>
        <div className="model-selection-field">
          <label htmlFor="logfire-frontend-token">Frontend application token</label>
          <div className="settings-key-row">
            <input
              id="logfire-frontend-token"
              className="input"
              type="password"
              autoComplete="off"
              spellCheck={false}
              value={
                frontendTokenDirty
                  ? frontendToken
                  : status.logfire_frontend.token_set
                    ? MASK
                    : ""
              }
              placeholder={status.logfire_frontend.token_set ? undefined : "Not set"}
              onChange={(event) => {
                let value = event.target.value;
                if (
                  !frontendTokenDirty &&
                  status.logfire_frontend.token_set &&
                  value.startsWith(MASK)
                ) {
                  value = value.slice(MASK.length);
                }
                setFrontendToken(value);
                setFrontendTokenDirty(true);
              }}
            />
            {status.logfire_frontend.token_set && (
              <Button
                variant="secondary"
                type="button"
                onClick={() => {
                  setFrontendToken("");
                  setFrontendTokenDirty(true);
                }}
              >
                Clear
              </Button>
            )}
          </div>
        </div>
        <label className="settings-same">
          <input
            type="checkbox"
            checked={sessionReplay}
            onChange={(event) => {
              setSessionReplay(event.target.checked);
              setSessionReplayDirty(true);
            }}
          />
          Record session replays
        </label>
        <p className="settings-explanation">
          Early access. Replay is off by default. When enabled, UI text and input values are
          recorded except on this Settings page; console capture stays off. Recording data is sent
          to your Logfire project. Reload this page after saving to apply frontend observability
          changes.
        </p>
      </div>
      <div className="form-footer">
        <div className="form-footer-actions">
          <Button onClick={() => void save()} disabled={!canSave || saving || payload === null}>
            {saving ? "Saving…" : "Save keys"}
          </Button>
        </div>
      </div>

      <Modal
        open={creatingProject}
        title="Create project"
        description="Projects isolate datasets, evaluators, agents, runs, and credentials."
        onClose={() => !projBusy && setCreatingProject(false)}
        footer={
          <div className="modal-actions">
            <Button
              variant="secondary"
              type="button"
              disabled={projBusy}
              onClick={() => setCreatingProject(false)}
            >
              Cancel
            </Button>
            <Button
              type="button"
              disabled={projBusy || newProjName.trim() === ""}
              onClick={() => void handleCreateProject()}
            >
              {projBusy ? "Creating…" : "Create"}
            </Button>
          </div>
        }
      >
        <div className="generate-form">
          <ErrorBanner error={projError} onDismiss={() => setProjError(null)} />
          <label className="field">
            <span className="field-label">Name</span>
            <input
              className="input"
              aria-label="New project name"
              value={newProjName}
              onChange={(event) => setNewProjName(event.target.value)}
            />
          </label>
          <label className="field">
            <span className="field-label">Description</span>
            <input
              className="input"
              aria-label="New project description"
              value={newProjDesc}
              onChange={(event) => setNewProjDesc(event.target.value)}
            />
          </label>
        </div>
      </Modal>

      <Modal
        open={editingProject !== null}
        title={`Edit project (${editingProject?.slug ?? ""})`}
        onClose={() => !projBusy && setEditingProject(null)}
        footer={
          <div className="modal-actions">
            <Button
              variant="secondary"
              type="button"
              disabled={projBusy}
              onClick={() => setEditingProject(null)}
            >
              Cancel
            </Button>
            <Button
              type="button"
              disabled={projBusy || editProjName.trim() === ""}
              onClick={() => void handleUpdateProject()}
            >
              {projBusy ? "Saving…" : "Save project"}
            </Button>
          </div>
        }
      >
        <div className="generate-form">
          <ErrorBanner error={projError} onDismiss={() => setProjError(null)} />
          <label className="field">
            <span className="field-label">Name</span>
            <input
              className="input"
              aria-label="Edit project name"
              value={editProjName}
              onChange={(event) => setEditProjName(event.target.value)}
            />
          </label>
          <label className="field">
            <span className="field-label">Description</span>
            <input
              className="input"
              aria-label="Edit project description"
              value={editProjDesc}
              onChange={(event) => setEditProjDesc(event.target.value)}
            />
          </label>
        </div>
      </Modal>

      <ConfirmDialog
        open={deletingProject !== null}
        title="Delete project?"
        message={
          deletingProject
            ? `Delete project "${deletingProject.name}" (${deletingProject.slug}) and its local workspace database? This cannot be undone.`
            : ""
        }
        confirmLabel="Delete"
        busy={projBusy}
        error={projError}
        onClose={() => setDeletingProject(null)}
        onConfirm={() => void handleDeleteProject()}
      />
    </section>
  );
}
