"use client";

import React, { useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  FileText,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  ShieldCheck,
  X,
} from "lucide-react";
import { useRetinaGuard } from "@/context/RetinaGuardContext";

interface WorkspaceShellProps {
  children: React.ReactNode;
}

export function WorkspaceShell({ children }: WorkspaceShellProps) {
  const {
    authenticatedDoctor,
    activeSection,
    setActiveSection,
    dashboardTab,
    setDashboardTab,
    currentScreening,
    profile,
    signOut,
  } = useRetinaGuard();

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const isHospitalAdmin = authenticatedDoctor?.role === "hospital_admin";

  const goDashboardTab = (tab: "overview" | "history" | "reports" | "approvals") => {
    setDashboardTab(tab);
    setActiveSection("dashboard");
    setMobileMenuOpen(false);
  };

  const goSection = (section: "upload" | "report") => {
    setActiveSection(section);
    setMobileMenuOpen(false);
  };

  const pageTitle =
    activeSection === "upload"
      ? "Upload the Photo"
      : activeSection === "results"
      ? "Screening Results"
      : activeSection === "report"
      ? "Reports"
      : dashboardTab === "history"
      ? "Screening History"
      : dashboardTab === "reports"
      ? "Reports"
      : dashboardTab === "approvals"
      ? "Doctor Approvals"
      : "Dashboard";

  const isDashboardOverview = activeSection === "dashboard" && dashboardTab === "overview";
  const isUploadPage = activeSection === "upload";
  const isResultsPage = activeSection === "results";
  const isHistoryPage = activeSection === "dashboard" && dashboardTab === "history";
  const isReportsPage =
    activeSection === "report" || (activeSection === "dashboard" && dashboardTab === "reports");
  const isApprovalsPage = activeSection === "dashboard" && dashboardTab === "approvals";

  const headerBackAction = isDashboardOverview
    ? null
    : isUploadPage
    ? { label: "Back to Dashboard", onClick: () => goDashboardTab("overview") }
    : isResultsPage
    ? { label: "Back to Upload the Photo", onClick: () => goSection("upload") }
    : isHistoryPage
    ? { label: "Back to Dashboard", onClick: () => goDashboardTab("overview") }
    : isReportsPage
    ? { label: "Back to Upload the Photo", onClick: () => goSection("upload") }
    : isApprovalsPage
    ? { label: "Back to Dashboard", onClick: () => goDashboardTab("overview") }
    : null;

  const headerForwardAction =
    isUploadPage || isResultsPage
      ? {
          label: "Forward to Reports",
          onClick: () =>
            currentScreening ? goSection("report") : goDashboardTab("reports"),
        }
      : null;

  return (
    <div className="rg-app-layout">
      {mobileMenuOpen && (
        <div
          className="rg-sidebar-backdrop"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside
        className={`rg-sidebar ${mobileMenuOpen ? "is-open" : ""}`}
        aria-label="Primary navigation"
      >
        <div className="rg-sidebar-brand">
          <div>
            <div className="rg-sidebar-brand-name">RetinaGuard</div>
            <div className="rg-sidebar-brand-sub">Clinical AI Decision Support</div>
          </div>
          <button
            type="button"
            className="rg-mobile-close"
            aria-label="Close menu"
            onClick={() => setMobileMenuOpen(false)}
          >
            <X size={18} />
          </button>
        </div>

        <nav className="rg-nav-list">
          <button
            type="button"
            className={`rg-nav-item ${
              activeSection === "dashboard" && dashboardTab === "overview" ? "is-active" : ""
            }`}
            onClick={() => goDashboardTab("overview")}
          >
            <LayoutDashboard size={17} aria-hidden="true" />
            <span>Dashboard</span>
          </button>

          <button
            type="button"
            className={`rg-nav-item ${
              activeSection === "dashboard" && dashboardTab === "history" ? "is-active" : ""
            }`}
            onClick={() => goDashboardTab("history")}
          >
            <History size={17} aria-hidden="true" />
            <span>Screening History</span>
          </button>

          <button
            type="button"
            className={`rg-nav-item ${
              activeSection === "report" ||
              (activeSection === "dashboard" && dashboardTab === "reports")
                ? "is-active"
                : ""
            }`}
            onClick={() =>
              currentScreening ? goSection("report") : goDashboardTab("reports")
            }
          >
            <FileText size={17} aria-hidden="true" />
            <span>Reports</span>
          </button>

          {isHospitalAdmin && (
            <button
              type="button"
              className={`rg-nav-item ${
                activeSection === "dashboard" && dashboardTab === "approvals" ? "is-active" : ""
              }`}
              onClick={() => goDashboardTab("approvals")}
            >
              <ShieldCheck size={17} aria-hidden="true" />
              <span>Doctor Approvals</span>
            </button>
          )}
        </nav>

        <div className="rg-sidebar-footer">
          {(profile.doctorName || profile.hospitalIdOrEmail) && (
            <div className="rg-sidebar-user">
              <div className="rg-sidebar-user-name">
                {profile.doctorName || profile.hospitalIdOrEmail}
              </div>
              {profile.doctorName && profile.hospitalIdOrEmail && (
                <div className="rg-sidebar-user-id">{profile.hospitalIdOrEmail}</div>
              )}
            </div>
          )}

          <button
            type="button"
            className="rg-nav-item rg-nav-signout"
            onClick={() => {
              setMobileMenuOpen(false);
              signOut();
            }}
          >
            <LogOut size={17} aria-hidden="true" />
            <span>Sign Out</span>
          </button>
        </div>
      </aside>

      <div className="rg-workspace-column">
        <header className="rg-topbar">
          <div className="rg-topbar-left">
            <button
              type="button"
              className="rg-mobile-menu-btn"
              aria-label="Open menu"
              onClick={() => setMobileMenuOpen(true)}
            >
              <Menu size={18} />
            </button>
            <h1 className="rg-topbar-title">{pageTitle}</h1>
          </div>

          {(headerBackAction || headerForwardAction) && (
            <div className="rg-topbar-nav" role="navigation" aria-label="Page navigation">
              {headerBackAction && (
                <button
                  type="button"
                  className="rg-topbar-arrow-btn"
                  aria-label={headerBackAction.label}
                  title={headerBackAction.label}
                  onClick={headerBackAction.onClick}
                >
                  <ArrowLeft size={18} aria-hidden="true" />
                </button>
              )}
              {headerForwardAction && (
                <button
                  type="button"
                  className="rg-topbar-arrow-btn"
                  aria-label={headerForwardAction.label}
                  title={headerForwardAction.label}
                  onClick={headerForwardAction.onClick}
                >
                  <ArrowRight size={18} aria-hidden="true" />
                </button>
              )}
            </div>
          )}
        </header>

        <main
          className={`rg-workspace-content ${
            activeSection === "dashboard" && dashboardTab === "overview"
              ? "rg-workspace-content-flush"
              : ""
          }`}
        >
          {children}
        </main>
      </div>
    </div>
  );
}
