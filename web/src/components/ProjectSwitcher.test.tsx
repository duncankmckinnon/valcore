import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import Layout from "./Layout";
import { ProjectProvider } from "./ProjectContext";
import { projects } from "../api/client";
import type { ProjectSummary } from "../api/types";

vi.mock("../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api/client")>();
  return {
    ...actual,
    projects: {
      list: vi.fn(),
      get: vi.fn(),
      create: vi.fn(),
      update: vi.fn(),
      activate: vi.fn(),
      remove: vi.fn(),
    },
  };
});

const projectsList = vi.mocked(projects.list);
const projectsCreate = vi.mocked(projects.create);
const projectsActivate = vi.mocked(projects.activate);

function makeProject(slug: string, name: string, active: boolean): ProjectSummary {
  return {
    slug,
    name,
    description: "",
    active,
    db_path: `/tmp/${slug}.db`,
    gateway_override: false,
    logfire_token_set: false,
    logfire_read_key_set: false,
    logfire_write_key_set: false,
    logfire_explore_url: null,
    logfire_frontend_trace_url: null,
    logfire_frontend_token_set: false,
    logfire_session_replay: false,
  };
}

function LocationProbe() {
  const loc = useLocation();
  return <div data-testid="location">{loc.pathname}</div>;
}

function renderShell(initialPath: string) {
  return render(
    <MemoryRouter initialEntries={[initialPath]}>
      <ProjectProvider>
        <Routes>
          <Route element={<Layout />}>
            <Route path="*" element={<LocationProbe />} />
          </Route>
        </Routes>
      </ProjectProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  projectsList.mockResolvedValue({
    active_project: "default",
    projects: [
      makeProject("default", "Default", true),
      makeProject("staging", "Staging", false),
    ],
  });
  projectsActivate.mockResolvedValue(makeProject("staging", "Staging", true));
  projectsCreate.mockResolvedValue(makeProject("prod", "Prod", true));
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("ProjectSwitcher", () => {
  it("switches active project and redirects from detail routes to list parent", async () => {
    const user = userEvent.setup();
    renderShell("/datasets/ds-123");

    const select = await screen.findByLabelText("Active project");
    await waitFor(() =>
      expect(screen.getByRole("option", { name: "Staging" })).toBeInTheDocument(),
    );

    projectsList.mockResolvedValueOnce({
      active_project: "staging",
      projects: [
        makeProject("default", "Default", false),
        makeProject("staging", "Staging", true),
      ],
    });
    await user.selectOptions(select, "staging");

    await waitFor(() => expect(projectsActivate).toHaveBeenCalledWith("staging"));
    expect(screen.getByTestId("location")).toHaveTextContent("/datasets");
  });

  it("creates and activates a new project from the sidebar modal", async () => {
    const user = userEvent.setup();
    renderShell("/runs/run-99");

    await screen.findByLabelText("Active project");
    await user.click(screen.getByRole("button", { name: "New project" }));
    await user.type(screen.getByLabelText("Project name"), "Prod");

    projectsList.mockResolvedValueOnce({
      active_project: "prod",
      projects: [
        makeProject("default", "Default", false),
        makeProject("staging", "Staging", false),
        makeProject("prod", "Prod", true),
      ],
    });
    await user.click(screen.getByRole("button", { name: "Create project" }));

    await waitFor(() =>
      expect(projectsCreate).toHaveBeenCalledWith({
        name: "Prod",
        description: "",
        activate: true,
      }),
    );
    expect(screen.getByTestId("location")).toHaveTextContent("/runs");
  });

  it("falls back gracefully to Default if projects.list rejects", async () => {
    projectsList.mockRejectedValueOnce(new Error("network offline"));
    renderShell("/");

    const select = await screen.findByLabelText("Active project");
    expect(select).toHaveValue("default");
  });
});
