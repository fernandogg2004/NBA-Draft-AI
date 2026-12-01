import { createBrowserRouter, Navigate } from "react-router-dom";
import { AppLayout } from "./components/AppLayout";
import { Board } from "./pages/Board";
import { MockPage } from "./pages/Mock";
import { ModelPage } from "./pages/Model";
import { ProspectPage } from "./pages/Prospect";
import { TeamsPage } from "./pages/Teams";

export const router = createBrowserRouter([
  {
    path: "/",
    element: <AppLayout />,
    children: [
      { index: true, element: <Navigate to="/board" replace /> },
      { path: "board", element: <Board /> },
      { path: "prospect/:id", element: <ProspectPage /> },
      { path: "teams", element: <TeamsPage /> },
      { path: "teams/:abbr", element: <TeamsPage /> },
      { path: "mock", element: <MockPage /> },
      { path: "model", element: <ModelPage /> },
      { path: "*", element: <Navigate to="/board" replace /> },
    ],
  },
]);
