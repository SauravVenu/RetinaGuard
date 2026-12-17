"use client";

import React from "react";
import { DashboardView } from "@/components/DashboardView";
import { HomeAuthView } from "@/components/HomeAuthView";
import { ReportView } from "@/components/ReportView";
import { ResultsView } from "@/components/ResultsView";
import { UploadView } from "@/components/UploadView";
import { WorkspaceShell } from "@/components/WorkspaceShell";
import { RetinaGuardProvider, useRetinaGuard } from "@/context/RetinaGuardContext";

function ActiveSectionRouter() {
  const { activeSection, isAuthenticated } = useRetinaGuard();

  if (!isAuthenticated || activeSection === "home") {
    return <HomeAuthView />;
  }

  return (
    <WorkspaceShell>
      {activeSection === "dashboard" && <DashboardView />}
      {activeSection === "upload" && <UploadView />}
      {activeSection === "results" && <ResultsView />}
      {activeSection === "report" && <ReportView />}
    </WorkspaceShell>
  );
}

export function RetinaGuardApp() {
  return (
    <RetinaGuardProvider>
      <ActiveSectionRouter />
    </RetinaGuardProvider>
  );
}
