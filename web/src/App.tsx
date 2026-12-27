import { Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { ProjectProvider } from "./components/ProjectContext";
import OverviewPage from "./pages/OverviewPage";
import EvaluatorsPage from "./pages/EvaluatorsPage";
import AgentsPage from "./pages/AgentsPage";
import DatasetsPage from "./pages/DatasetsPage";
import AnnotationsPage from "./pages/AnnotationsPage";
import RunsPage from "./pages/RunsPage";
import DocsRedirect from "./pages/DocsRedirect";
import SettingsPage from "./pages/SettingsPage";

// All routes are declared here up front. The route table is maintained alongside the
// pages, so adding or moving a route means editing this file.
export default function App() {
  return (
    <ProjectProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<OverviewPage />} />
          <Route path="/evaluators" element={<EvaluatorsPage />} />
          <Route path="/evaluators/:id" element={<EvaluatorsPage />} />
          <Route path="/agents" element={<AgentsPage />} />
          <Route path="/agents/:id" element={<AgentsPage />} />
          <Route path="/datasets" element={<DatasetsPage />} />
          <Route path="/datasets/:id" element={<DatasetsPage />} />
          <Route path="/annotations" element={<AnnotationsPage />} />
          <Route path="/annotations/:datasetId" element={<AnnotationsPage />} />
          <Route path="/annotations/:datasetId/:labelSetId" element={<AnnotationsPage />} />
          <Route
            path="/annotations/:datasetId/:labelSetId/rows/:rowId"
            element={<AnnotationsPage />}
          />
          <Route path="/runs" element={<RunsPage />} />
          <Route path="/runs/compare" element={<RunsPage />} />
          <Route path="/runs/:id" element={<RunsPage />} />
          {/* Preserve bookmarks from the former embedded docs while keeping the website
              as the single source of truth. */}
          <Route path="/docs" element={<DocsRedirect />} />
          <Route path="/docs/:slug" element={<DocsRedirect />} />
          <Route path="/settings" element={<SettingsPage />} />
        </Route>
      </Routes>
    </ProjectProvider>
  );
}
