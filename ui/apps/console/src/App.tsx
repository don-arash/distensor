import { lazy, Suspense } from "react";
import { Navigate, Route, Routes } from "react-router-dom";

import { useAuth } from "./lib/store";
import LandingRoute from "./routes/landing";
import LoginRoute from "./routes/login";
import LoginCallbackRoute from "./routes/login-callback";
import OverviewRoute from "./routes/overview";
import RunsListRoute from "./routes/runs/list";
import RunDetailRoute from "./routes/runs/detail";
import NewRunRoute from "./routes/runs/new";
import WorkersListRoute from "./routes/workers/list";
import WorkerDetailRoute from "./routes/workers/detail";
import EarningsRoute from "./routes/earnings";
import AdminCapacityRoute from "./routes/admin/capacity";
import AdminProvidersRoute from "./routes/admin/providers";
import AdminWorkersRoute from "./routes/admin/workers";
import { Shell } from "./components/Shell";

const OnboardingRoute = lazy(() => import("./routes/onboarding"));
const SettingsRoute = lazy(() => import("./routes/settings"));

export default function App() {
  const roles = useAuth((s) => s.roles);
  const activeRole = useAuth((s) => s.activeRole);

  if (!activeRole) {
    return (
      <Suspense>
        <Routes>
          <Route path="/" element={<LandingRoute />} />
          <Route path="/login" element={<LoginRoute />} />
          <Route path="/login/callback" element={<LoginCallbackRoute />} />
          <Route path="/onboarding" element={<OnboardingRoute />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    );
  }

  return (
    <Shell>
      <Suspense>
        <Routes>
          <Route path="/" element={<OverviewRoute />} />
          <Route path="/settings" element={<SettingsRoute />} />

          {/* Trainer (user) views */}
          {roles.includes("user") && (
            <>
              <Route path="/runs" element={<RunsListRoute />} />
              <Route path="/runs/new" element={<NewRunRoute />} />
              <Route path="/runs/:runId" element={<RunDetailRoute />} />
            </>
          )}

          {/* Provider views */}
          {roles.includes("provider") && (
            <>
              <Route path="/workers" element={<WorkersListRoute />} />
              <Route path="/workers/:nodeId" element={<WorkerDetailRoute />} />
              <Route path="/earnings" element={<EarningsRoute />} />
            </>
          )}

          {/* Admin views */}
          {roles.includes("admin") && (
            <>
              <Route path="/admin/capacity" element={<AdminCapacityRoute />} />
              <Route path="/admin/providers" element={<AdminProvidersRoute />} />
              <Route path="/admin/workers" element={<AdminWorkersRoute />} />
            </>
          )}

          <Route path="/login" element={<Navigate to="/" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </Shell>
  );
}
