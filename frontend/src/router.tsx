import { lazy, Suspense, type ReactNode } from "react";
import { createBrowserRouter, Navigate } from "react-router-dom";
import { AppLayout } from "./components/AppLayout";
import { Loading } from "./components/ui";

// Pages load on demand: the charting library only ships with the pages that draw charts.
const Board = lazy(() => import("./pages/Board").then((m) => ({ default: m.Board })));
const ProspectPage = lazy(() => import("./pages/Prospect").then((m) => ({ default: m.ProspectPage })));
const TeamsPage = lazy(() => import("./pages/Teams").then((m) => ({ default: m.TeamsPage })));
const MockPage = lazy(() => import("./pages/Mock").then((m) => ({ default: m.MockPage })));
const ComparePage = lazy(() => import("./pages/Compare").then((m) => ({ default: m.ComparePage })));
const MyBoardPage = lazy(() => import("./pages/MyBoard").then((m) => ({ default: m.MyBoardPage })));
const ModelPage = lazy(() => import("./pages/Model").then((m) => ({ default: m.ModelPage })));

const page = (el: ReactNode) => <Suspense fallback={<Loading />}>{el}</Suspense>;

export const router = createBrowserRouter([
  {
    path: "/",
    element: <AppLayout />,
    children: [
      { index: true, element: <Navigate to="/board" replace /> },
      { path: "board", element: page(<Board />) },
      { path: "prospect/:id", element: page(<ProspectPage />) },
      { path: "teams", element: page(<TeamsPage />) },
      { path: "teams/:abbr", element: page(<TeamsPage />) },
      { path: "mock", element: page(<MockPage />) },
      { path: "compare", element: page(<ComparePage />) },
      { path: "my-board", element: page(<MyBoardPage />) },
      { path: "model", element: page(<ModelPage />) },
      { path: "*", element: <Navigate to="/board" replace /> },
    ],
  },
]);
