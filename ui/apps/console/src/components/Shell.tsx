import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";

import { useAuth } from "../lib/store";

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
    { to: "/earnings", label: "Earnings" },
  ],
  admin: [
    { to: "/", label: "Overview" },
    { to: "/admin/capacity", label: "Capacity" },
    { to: "/admin/workers", label: "Workers" },
    { to: "/admin/providers", label: "Providers" },
  ],
};

export function Shell({ children }: { children: ReactNode }) {
  const role = useAuth((s) => s.role);
  const identity = useAuth((s) => s.identity);
  const signOut = useAuth((s) => s.signOut);

  const items = role ? NAV[role] : [];
  const roleLabel =
    role === "user"
      ? "Trainer"
      : role
        ? role[0].toUpperCase() + role.slice(1)
        : "";

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">dis<span className="t">T</span>ensor<span className="cursor" /></div>
        <div className="role-label">{roleLabel}</div>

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
