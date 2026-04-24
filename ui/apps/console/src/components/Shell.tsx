import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";

import { useAuth, type Role } from "../lib/store";

interface NavItem {
  to: string;
  label: string;
}

const NAV: Record<string, NavItem[]> = {
  user: [
    { to: "/", label: "Overview" },
    { to: "/runs", label: "Runs" },
    { to: "/runs/new", label: "Submit run" },
  ],
  provider: [
    { to: "/", label: "Overview" },
    { to: "/workers", label: "Workers" },
    { to: "/earnings", label: "Contribution" },
  ],
  admin: [
    { to: "/", label: "Overview" },
    { to: "/admin/capacity", label: "Capacity" },
    { to: "/admin/workers", label: "Workers" },
    { to: "/admin/providers", label: "Providers" },
  ],
};

const ROLE_LABELS: Record<Role, string> = {
  user: "Trainer",
  provider: "Provider",
  admin: "Admin",
};

export function Shell({ children }: { children: ReactNode }) {
  const roles = useAuth((s) => s.roles);
  const activeRole = useAuth((s) => s.activeRole);
  const identity = useAuth((s) => s.identity);
  const signOut = useAuth((s) => s.signOut);
  const switchRole = useAuth((s) => s.switchRole);

  const items = activeRole ? NAV[activeRole] : [];

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">dis<span className="t">T</span>ensor<span className="cursor" /></div>

        {/* Role switcher (dual-role) or label (single role) */}
        {roles.length > 1 ? (
          <div className="role-switcher">
            {roles.map((r) => (
              <button
                key={r}
                className={r === activeRole ? "active" : ""}
                onClick={() => switchRole(r)}
              >
                {ROLE_LABELS[r]}
              </button>
            ))}
          </div>
        ) : (
          <div className="role-label">{activeRole ? ROLE_LABELS[activeRole] : ""}</div>
        )}

        {items.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.to === "/"}
            className={({ isActive }) => (isActive ? "active" : "")}
          >
            {item.label}
          </NavLink>
        ))}

        <div className="group">Resources</div>
        <a href="/docs/" className="docs-link">
          Documentation
        </a>
        <NavLink
          to="/settings"
          className={({ isActive }) => (isActive ? "active" : "")}
        >
          Settings
        </NavLink>

        <div className="footer">
          <div className="user-info">
            {identity?.email ?? identity?.id ?? ""}
          </div>
          <button onClick={signOut}>Sign out</button>
        </div>
      </aside>

      <main className="main">
        <div className="fade-in">{children}</div>
      </main>
    </div>
  );
}
