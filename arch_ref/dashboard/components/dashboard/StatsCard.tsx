import { LucideIcon } from "lucide-react";
import { cn } from "@/lib/utils";

interface StatsCardProps {
  title: string;
  value: string | number;
  change?: string;
  trend?: "up" | "down" | "neutral";
  icon: LucideIcon;
  variant?: "default" | "primary" | "secondary" | "accent";
}

export function StatsCard({ title, value, change, trend, icon: Icon, variant = "default" }: StatsCardProps) {
  
  const colorStyles = {
      default: "from-blue-500/5 to-purple-500/5 hover:border-primary-500/30 text-primary-400",
      primary: "from-primary-500/10 to-primary-500/5 hover:border-primary-400/50 text-primary-400",
      secondary: "from-secondary-500/10 to-secondary-500/5 hover:border-secondary-400/50 text-secondary-400",
      accent: "from-accent-500/10 to-accent-500/5 hover:border-accent-400/50 text-accent-400",
  };

  const iconStyles = {
      default: "bg-primary-500/10 text-primary-400 shadow-[0_0_10px_rgba(0,240,255,0.1)]",
      primary: "bg-primary-500/20 text-primary-300 shadow-[0_0_15px_rgba(0,240,255,0.2)]",
      secondary: "bg-secondary-500/20 text-secondary-300 shadow-[0_0_15px_rgba(189,0,255,0.2)]",
      accent: "bg-accent-500/20 text-accent-300 shadow-[0_0_15px_rgba(255,0,85,0.2)]",
  };

  return (
    <div className={cn(
        "group relative overflow-hidden rounded-2xl border border-white/5 backdrop-blur-xl p-6 transition-all duration-300 hover:-translate-y-1 hover:shadow-2xl",
        "bg-gradient-to-br",
        colorStyles[variant]
    )}>
      {/* Hover Glow Effect */}
      <div className="absolute inset-0 bg-gradient-to-br from-white/5 to-transparent opacity-0 transition-opacity duration-500 group-hover:opacity-100 pointer-events-none" />
      <div className="absolute -right-10 -top-10 h-32 w-32 rounded-full bg-primary-500/20 blur-3xl opacity-0 group-hover:opacity-100 transition-opacity duration-700" />
      
      <div className="relative flex items-center justify-between mb-4">
        <p className="text-sm font-medium text-neutral-400 group-hover:text-white transition-colors">{title}</p>
        <div className={cn(
            "rounded-xl p-2.5 transition-all duration-300 group-hover:scale-110",
            iconStyles[variant]
        )}>
          <Icon className="h-5 w-5" />
        </div>
      </div>
      
      <div className="relative flex items-baseline gap-2">
        <p className="text-3xl font-bold tracking-tight text-white font-mono group-hover:text-glow transition-all duration-300">
            {value}
        </p>
      </div>
      
      {change && (
          <div className="mt-2 flex items-center gap-2">
            <span
                className={cn(
                "text-xs font-medium px-2 py-0.5 rounded-full border",
                trend === "up" ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20" : 
                trend === "down" ? "bg-red-500/10 text-red-400 border-red-500/20" : 
                "bg-neutral-500/10 text-neutral-400 border-neutral-500/20"
                )}
            >
                {trend === "up" ? "↑" : trend === "down" ? "↓" : "•"} {change}
            </span>
            <span className="text-xs text-neutral-500">vs last period</span>
          </div>
        )}
    </div>
  );
}



