"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { 
  LayoutDashboard, 
  Server, 
  Activity, 
  Shield, 
  Settings, 
  FileText,
  CreditCard,
  Wallet,
  LogOut,
  Cpu
} from "lucide-react";
import { cn } from "@/lib/utils";
import { useAuth } from "@/contexts/AuthContext";

export function Sidebar() {
  const pathname = usePathname();
  const { user, logout } = useAuth();

  // Build navigation based on user roles
  const navigation = [
    // Always visible
    { name: "Dashboard", href: "/", icon: LayoutDashboard, visible: true },
    
    // Researcher sections
    { name: "Jobs", href: "/jobs", icon: Activity, visible: user?.isResearcher },
    { name: "Billing", href: "/billing", icon: CreditCard, visible: user?.isResearcher },
    
    // Provider sections
    { name: "Workers", href: "/workers", icon: Server, visible: user?.isProvider },
    { name: "Earnings", href: "/earnings", icon: Wallet, visible: user?.isProvider },
    
    // Always visible
    { name: "Verification", href: "/verification", icon: Shield, visible: true },
    { name: "Docs", href: "/docs", icon: FileText, visible: true },
    { name: "Settings", href: "/settings", icon: Settings, visible: true },
  ].filter(item => item.visible);

  return (
    <div className="flex h-full w-72 flex-col glass-panel border-r-0 border-white/5 relative overflow-hidden">
        {/* Ambient Glow */}
        <div className="absolute top-0 left-0 w-full h-64 bg-primary-500/5 blur-3xl pointer-events-none" />

      <div className="flex h-20 items-center px-6 relative z-10">
        <div className="flex items-center gap-3 group cursor-pointer">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-primary-500/20 to-secondary-500/20 border border-primary-500/30 flex items-center justify-center shadow-[0_0_20px_rgba(0,240,255,0.2)] group-hover:shadow-[0_0_30px_rgba(0,240,255,0.4)] transition-all duration-500">
             <Cpu className="w-6 h-6 text-primary-400 group-hover:text-primary-300 transition-colors" />
          </div>
          <div className="flex flex-col">
            <span className="text-lg font-bold text-white tracking-wide group-hover:text-glow transition-all duration-300">
                DISTENSOR
            </span>
            <span className="text-[10px] text-primary-400/80 tracking-[0.2em] font-mono uppercase">
                Compute Mesh
            </span>
          </div>
        </div>
      </div>

      <nav className="flex-1 space-y-1 px-4 py-6 overflow-y-auto relative z-10 custom-scrollbar">
        {navigation.map((item) => {
          const isActive = pathname === item.href;
          return (
            <Link
              key={item.name}
              href={item.href}
              className={cn(
                "group flex items-center px-4 py-3 text-sm font-medium rounded-xl transition-all duration-300 border border-transparent",
                isActive
                  ? "bg-primary-500/10 text-white border-primary-500/20 shadow-[0_0_15px_rgba(0,240,255,0.1)]"
                  : "text-neutral-400 hover:bg-white/5 hover:text-white hover:border-white/5"
              )}
            >
              <item.icon
                className={cn(
                  "mr-3 h-5 w-5 flex-shrink-0 transition-all duration-300",
                  isActive 
                    ? "text-primary-400 drop-shadow-[0_0_8px_rgba(0,240,255,0.6)]" 
                    : "text-neutral-500 group-hover:text-primary-400"
                )}
              />
              {item.name}
              {isActive && (
                  <div className="ml-auto w-1.5 h-1.5 rounded-full bg-primary-400 shadow-[0_0_5px_rgba(0,240,255,1)] animate-pulse" />
              )}
            </Link>
          );
        })}
      </nav>
      
      <div className="p-4 border-t border-white/5 relative z-10 bg-black/20 backdrop-blur-md">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3 overflow-hidden">
            <div className="h-10 w-10 rounded-full bg-gradient-to-br from-neutral-800 to-neutral-900 border border-white/10 flex items-center justify-center text-white text-sm font-bold shadow-lg shrink-0">
              {user?.name?.[0]?.toUpperCase() || user?.email?.[0]?.toUpperCase() || "U"}
            </div>
            <div className="flex flex-col min-w-0">
              <p className="text-sm font-medium text-white truncate max-w-[120px]">
                {user?.name || user?.email?.split("@")[0] || "User"}
              </p>
              <div className="flex gap-1 flex-wrap">
                {user?.isResearcher && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-blue-500/10 text-blue-400 border border-blue-500/20">
                    Researcher
                  </span>
                )}
                {user?.isProvider && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                    Provider
                  </span>
                )}
              </div>
            </div>
          </div>
          <button
            onClick={logout}
            className="p-2 text-neutral-500 hover:text-white hover:bg-red-500/10 hover:border-red-500/20 border border-transparent rounded-lg transition-all duration-200"
            title="Logout"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
