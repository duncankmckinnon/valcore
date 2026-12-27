import { useState, type ComponentType } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import {
  AnnotationIcon,
  CompareIcon,
  DatasetIcon,
  DocsIcon,
  EvaluatorIcon,
  OverviewIcon,
  RunIcon,
  SettingsIcon,
} from "./icons";
import { DOCS_BASE_URL } from "../docsLinks";
import { useProjects } from "./ProjectContext";
import { Button, ErrorBanner, Modal } from "./ui";

type NavItem = { to: string; label: string; Icon: ComponentType<{ className?: string }> };
type NavSection = { label: string; items: NavItem[] };

// The authoring flow leads the sidebar, with agents first, then evaluators and data.
const OVERVIEW: NavItem = { to: "/", label: "Overview", Icon: OverviewIcon };
const SETTINGS: NavItem = { to: "/settings", label: "Settings", Icon: SettingsIcon };
const SECTIONS: NavSection[] = [
  {
    label: "Author",
    items: [
      { to: "/agents", label: "Agents", Icon: EvaluatorIcon },
      { to: "/evaluators", label: "Evals", Icon: EvaluatorIcon },
      { to: "/datasets", label: "Datasets", Icon: DatasetIcon },
      { to: "/annotations", label: "Annotations", Icon: AnnotationIcon },
    ],
  },
  {
    label: "Measure",
    items: [
      { to: "/runs", label: "Runs", Icon: RunIcon },
      { to: "/runs/compare", label: "Compare", Icon: CompareIcon },
    ],
  },
];

function detailParentRoute(pathname: string): string | null {
  if (/^\/datasets\/[^/]+/.test(pathname)) return "/datasets";
  if (/^\/evaluators\/[^/]+/.test(pathname)) return "/evaluators";
  if (/^\/agents\/[^/]+/.test(pathname)) return "/agents";
  if (/^\/annotations\/[^/]+/.test(pathname)) return "/annotations";
  if (/^\/runs\/[^/]+/.test(pathname) && pathname !== "/runs/compare") return "/runs";
  return null;
}

function NavItemLink({ to, label, Icon, end }: NavItem & { end?: boolean }) {
  return (
    <NavLink
      to={to}
      end={end}
      className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
    >
      <span className="nav-icon">
        <Icon />
      </span>
      <span className="nav-label">{label}</span>
    </NavLink>
  );
}

export default function Layout() {
  const { projects, activeProject, projectEpoch, switchProject, createProject } = useProjects();
  const location = useLocation();
  const navigate = useNavigate();

  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [newDescription, setNewDescription] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [createError, setCreateError] = useState<unknown>(null);

  function redirectIfDetail() {
    const parent = detailParentRoute(location.pathname);
    if (parent) navigate(parent);
  }

  async function handleSelectProject(slug: string) {
    if (slug === activeProject) return;
    await switchProject(slug);
    redirectIfDetail();
  }

  async function handleCreateProject() {
    const trimmed = newName.trim();
    if (!trimmed) return;
    setSubmitting(true);
    setCreateError(null);
    try {
      await createProject({
        name: trimmed,
        description: newDescription.trim(),
        activate: true,
      });
      setCreating(false);
      setNewName("");
      setNewDescription("");
      redirectIfDetail();
    } catch (err) {
      setCreateError(err);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="layout">
      <nav className="nav">
        <div className="nav-top">
          <div className="nav-brand-row">
            <span className="nav-logo-stage">
              <img className="nav-logo" src="/logo.png" alt="" />
            </span>
            <span>
              <span className="nav-brand">valcore</span>
              <span className="nav-brand-meta">evaluation workbench</span>
            </span>
          </div>
          <span className="nav-live" title="Local workspace is active">
            <span className="nav-live-dot" /> local
          </span>
        </div>
        <div className="nav-project">
          <div className="nav-project-row">
            <select
              className="nav-project-select"
              aria-label="Active project"
              value={activeProject}
              onChange={(event) => void handleSelectProject(event.target.value)}
            >
              {projects.map((proj) => (
                <option key={proj.slug} value={proj.slug}>
                  {proj.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="nav-project-add"
              aria-label="New project"
              title="Create project"
              onClick={() => {
                setCreateError(null);
                setCreating(true);
              }}
            >
              +
            </button>
          </div>
        </div>
        {SECTIONS.map((section) => (
          <div className="nav-section" key={section.label}>
            <div className="nav-section-label">{section.label}</div>
            {section.items.map((item) => (
              <NavItemLink key={item.to} {...item} />
            ))}
          </div>
        ))}
        {/* `end` keeps the "/" link from matching every route and staying active. */}
        <NavItemLink {...OVERVIEW} end />
        <NavItemLink {...SETTINGS} />
        <div className="nav-external">
          <a className="nav-link" href={DOCS_BASE_URL} target="_blank" rel="noreferrer">
            <span className="nav-icon"><DocsIcon /></span>
            <span className="nav-label">Docs</span>
          </a>
        </div>
        <div className="nav-footer">
          <span className="nav-footer-dot" />
          <span><strong>Local-first</strong> Your evaluation data stays under your control.</span>
        </div>
      </nav>
      <main className="content-wrap">
        <div className="content-glow" aria-hidden="true" />
        <div className="content">
          <Outlet key={`${activeProject}-${projectEpoch}`} />
        </div>
      </main>
      <Modal
        open={creating}
        title="New project"
        description="Projects isolate datasets, evaluators, agents, runs, and credentials."
        onClose={() => !submitting && setCreating(false)}
        footer={
          <div className="modal-actions">
            <Button
              variant="secondary"
              type="button"
              disabled={submitting}
              onClick={() => setCreating(false)}
            >
              Cancel
            </Button>
            <Button
              type="button"
              disabled={submitting || newName.trim() === ""}
              onClick={() => void handleCreateProject()}
            >
              {submitting ? "Creating…" : "Create project"}
            </Button>
          </div>
        }
      >
        <div className="generate-form">
          <ErrorBanner error={createError} onDismiss={() => setCreateError(null)} />
          <label className="field">
            <span className="field-label">Project name</span>
            <input
              className="input"
              aria-label="Project name"
              value={newName}
              onChange={(event) => setNewName(event.target.value)}
              placeholder="e.g. Support Agent Prod"
            />
          </label>
          <label className="field">
            <span className="field-label">Description (optional)</span>
            <input
              className="input"
              aria-label="Project description"
              value={newDescription}
              onChange={(event) => setNewDescription(event.target.value)}
              placeholder="What this workspace evaluates"
            />
          </label>
        </div>
      </Modal>
    </div>
  );
}
