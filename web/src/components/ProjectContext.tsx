import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { projects as projectsApi } from "../api/client";
import type { ProjectCreate, ProjectSummary, ProjectUpdate } from "../api/types";

export interface ProjectContextValue {
  projects: ProjectSummary[];
  activeProject: string;
  projectEpoch: number;
  loading: boolean;
  refreshProjects: () => Promise<void>;
  switchProject: (slug: string) => Promise<void>;
  createProject: (input: ProjectCreate) => Promise<ProjectSummary>;
  updateProject: (slug: string, input: ProjectUpdate) => Promise<ProjectSummary>;
  deleteProject: (slug: string) => Promise<void>;
}

const DEFAULT_SUMMARY: ProjectSummary = {
  slug: "default",
  name: "Default",
  description: "Default local workspace.",
  active: true,
  db_path: "",
  gateway_override: false,
  logfire_token_set: false,
  logfire_read_key_set: false,
  logfire_write_key_set: false,
  logfire_explore_url: null,
  logfire_frontend_trace_url: null,
  logfire_frontend_token_set: false,
  logfire_session_replay: false,
};

const FALLBACK_CONTEXT: ProjectContextValue = {
  projects: [DEFAULT_SUMMARY],
  activeProject: "default",
  projectEpoch: 0,
  loading: false,
  refreshProjects: async () => {},
  switchProject: async () => {},
  createProject: async () => DEFAULT_SUMMARY,
  updateProject: async () => DEFAULT_SUMMARY,
  deleteProject: async () => {},
};

const ProjectContext = createContext<ProjectContextValue>(FALLBACK_CONTEXT);

export function ProjectProvider({ children }: { children: ReactNode }) {
  const [projects, setProjects] = useState<ProjectSummary[]>([DEFAULT_SUMMARY]);
  const [activeProject, setActiveProject] = useState("default");
  const [projectEpoch, setProjectEpoch] = useState(0);
  const [loading, setLoading] = useState(true);

  const refreshProjects = useCallback(async () => {
    try {
      const result = await projectsApi.list();
      setProjects(result.projects.length > 0 ? result.projects : [DEFAULT_SUMMARY]);
      setActiveProject(result.active_project);
    } catch {
      // Isolated tests or offline shells stay usable on the default project.
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshProjects();
  }, [refreshProjects]);

  const switchProject = useCallback(
    async (slug: string) => {
      await projectsApi.activate(slug);
      setActiveProject(slug);
      setProjectEpoch((n) => n + 1);
      await refreshProjects();
    },
    [refreshProjects],
  );

  const createProject = useCallback(
    async (input: ProjectCreate) => {
      const created = await projectsApi.create(input);
      if (input.activate) {
        setActiveProject(created.slug);
        setProjectEpoch((n) => n + 1);
      }
      await refreshProjects();
      return created;
    },
    [refreshProjects],
  );

  const updateProject = useCallback(
    async (slug: string, input: ProjectUpdate) => {
      const updated = await projectsApi.update(slug, input);
      await refreshProjects();
      return updated;
    },
    [refreshProjects],
  );

  const deleteProject = useCallback(
    async (slug: string) => {
      const wasActive = slug === activeProject;
      const result = await projectsApi.remove(slug);
      if (wasActive || result.active_project !== activeProject) {
        setActiveProject(result.active_project);
        setProjectEpoch((n) => n + 1);
      }
      await refreshProjects();
    },
    [activeProject, refreshProjects],
  );

  return (
    <ProjectContext.Provider
      value={{
        projects,
        activeProject,
        projectEpoch,
        loading,
        refreshProjects,
        switchProject,
        createProject,
        updateProject,
        deleteProject,
      }}
    >
      {children}
    </ProjectContext.Provider>
  );
}

export function useProjects(): ProjectContextValue {
  return useContext(ProjectContext);
}
