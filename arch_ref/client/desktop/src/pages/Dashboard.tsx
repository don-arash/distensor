import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDaemon } from '../lib/daemon';
import clsx from 'clsx';

export default function Dashboard() {
  const navigate = useNavigate();
  const { status, hardware, isConnected, start, stop } = useDaemon();
  const [isToggling, setIsToggling] = useState(false);
  const [showAllTasks, setShowAllTasks] = useState(false);

  const isRunning = status?.state === 'running';
  const isStarting = status?.state === 'starting';
  const isStopping = status?.state === 'stopping';

  const handleToggle = async () => {
    setIsToggling(true);
    try {
      if (isRunning) {
        await stop();
      } else {
        await start();
      }
    } catch (err) {
      console.error('Toggle failed:', err);
    } finally {
      setIsToggling(false);
    }
  };

  const formatUptime = (seconds: number) => {
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const secs = Math.floor(seconds % 60);
    if (hours > 0) {
      return `${hours}h ${minutes}m`;
    }
    if (minutes > 0) {
      return `${minutes}m ${secs}s`;
    }
    return `${secs}s`;
  };

  const formatEarnings = (amount: number) => {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD',
      minimumFractionDigits: 4,
    }).format(amount);
  };

  const formatFlops = (flops: number) => {
    if (flops >= 1e12) {
      return `${(flops / 1e12).toFixed(2)} TFLOPS`;
    } else if (flops >= 1e9) {
      return `${(flops / 1e9).toFixed(2)} GFLOPS`;
    } else if (flops >= 1e6) {
      return `${(flops / 1e6).toFixed(2)} MFLOPS`;
    } else if (flops >= 1e3) {
      return `${(flops / 1e3).toFixed(2)} KFLOPS`;
    }
    return `${flops.toFixed(0)} FLOPS`;
  };

  const formatTime = (ms: number) => {
    if (ms >= 1000) {
      return `${(ms / 1000).toFixed(2)}s`;
    }
    return `${ms.toFixed(0)}ms`;
  };

  const formatDate = (timestamp: number) => {
    const date = new Date(timestamp * 1000);
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  };

  // Calculate total FLOPS from task history
  const totalFlops = status?.task_history?.reduce((acc, task) => acc + task.flops, 0) || 0;
  const avgFlopsPerTask = status?.task_history?.length 
    ? totalFlops / status.task_history.length 
    : 0;

  // Group tasks by job_id
  const tasksByJob = status?.task_history?.reduce((acc, task) => {
    if (!acc[task.job_id]) {
      acc[task.job_id] = [];
    }
    acc[task.job_id].push(task);
    return acc;
  }, {} as Record<string, typeof status.task_history>) || {};

  const displayedTasks = showAllTasks 
    ? status?.task_history || []
    : (status?.task_history || []).slice(0, 5);

  return (
    <div className="h-full flex flex-col">
      {/* Title bar */}
      <div className="titlebar h-14 flex items-center justify-between px-6 border-b border-white/5 bg-surface/50 backdrop-blur-md">
        <div className="flex items-center gap-3">
            <div className="relative flex h-3 w-3">
              <span className={clsx("animate-ping absolute inline-flex h-full w-full rounded-full opacity-75", isConnected ? "bg-primary-400" : "bg-red-400")}></span>
              <span className={clsx("relative inline-flex rounded-full h-3 w-3", isConnected ? "bg-primary-500" : "bg-red-500")}></span>
            </div>
          <span className="text-xs font-medium tracking-wider text-neutral-400 uppercase">
            {isConnected ? (status?.coordinator_connected ? 'Connected to Mesh' : 'Daemon Active') : 'Offline'}
          </span>
        </div>
        <button
          onClick={() => navigate('/settings')}
          className="p-2 rounded-lg hover:bg-white/5 text-neutral-400 hover:text-white transition-colors"
        >
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
          </svg>
        </button>
      </div>

      {/* Main content */}
      <div className="flex-1 p-6 overflow-auto custom-scrollbar space-y-6">
        {/* Status card */}
        <div className="glass-panel rounded-2xl p-8 relative overflow-hidden group">
          <div className="absolute top-0 right-0 w-64 h-64 bg-primary-500/10 blur-[100px] -translate-y-1/2 translate-x-1/2 group-hover:bg-primary-500/20 transition-all duration-700" />
          
          <div className="flex items-center justify-between relative z-10">
            <div>
              <h2 className="text-xl font-bold text-white tracking-tight">Worker Status</h2>
              <div className="flex items-center gap-3 mt-2">
                  <span className="text-sm text-neutral-400 font-medium">
                    {hardware?.device_name || 'Unknown Device'}
                  </span>
                  {status?.worker_id && (
                    <span className="text-xs text-primary-400/60 font-mono px-2 py-0.5 rounded-md bg-primary-500/10 border border-primary-500/10">
                      {status.worker_id.slice(0, 8)}...
                    </span>
                  )}
              </div>
            </div>
            
            {/* Power button */}
            <button
              onClick={handleToggle}
              disabled={isToggling || isStarting || isStopping}
              className={clsx(
                "relative w-16 h-16 rounded-2xl transition-all duration-500 flex items-center justify-center group/btn overflow-hidden border",
                isRunning
                  ? "bg-gradient-to-br from-primary-500 to-primary-600 border-primary-400 shadow-[0_0_30px_rgba(0,240,255,0.4)] hover:shadow-[0_0_50px_rgba(0,240,255,0.6)]"
                  : "bg-dark-700 border-white/10 hover:border-white/20 hover:bg-dark-600"
              )}
            >
                <div className={clsx("absolute inset-0 bg-gradient-to-t from-black/20 to-transparent opacity-0 transition-opacity", isRunning && "opacity-100")}></div>
              {isToggling || isStarting || isStopping ? (
                <div className="w-6 h-6 border-2 border-white/80 border-t-transparent rounded-full animate-spin" />
              ) : (
                <svg
                  className={clsx("w-6 h-6 relative z-10 transition-transform duration-300 group-hover/btn:scale-110", isRunning ? "text-white" : "text-neutral-400")}
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2.5}
                    d="M5.636 5.636a9 9 0 1012.728 0M12 3v9"
                  />
                </svg>
              )}
            </button>
          </div>

          <div className="mt-6 flex items-center gap-4">
             <div className={clsx("px-4 py-1.5 rounded-full text-sm font-medium border backdrop-blur-md flex items-center gap-2 transition-colors duration-300",
                isRunning
                  ? "bg-primary-500/10 text-primary-300 border-primary-500/20"
                  : status?.state === 'error'
                  ? "bg-red-500/10 text-red-300 border-red-500/20"
                  : "bg-white/5 text-neutral-400 border-white/5"
              )}>
                <div className={clsx("w-1.5 h-1.5 rounded-full", isRunning ? "bg-primary-400 animate-pulse" : status?.state === 'error' ? "bg-red-400" : "bg-neutral-500")} />
                {isRunning ? 'ACTIVE' : isStarting ? 'STARTING' : isStopping ? 'STOPPING' : status?.state === 'error' ? 'ERROR' : 'STOPPED'}
              </div>
              
              {status?.error_message && (
                 <span className="text-sm text-red-400 animate-pulse">{status.error_message}</span>
              )}
          </div>
        </div>

        {/* Active Task Card */}
        {status?.current_task && (
          <div className="glass-panel rounded-2xl p-6 border border-primary-500/30 relative overflow-hidden">
             <div className="absolute inset-0 bg-primary-500/5 animate-pulse-slow" />
             <div className="relative z-10">
                <div className="flex items-center gap-3 mb-4">
                <div className="w-2 h-2 rounded-full bg-primary-400 shadow-[0_0_10px_rgba(0,240,255,0.8)] animate-pulse" />
                <span className="text-sm font-bold text-primary-300 tracking-wider uppercase">Processing Task</span>
                </div>
                <div className="grid grid-cols-3 gap-4">
                    <div className="bg-black/20 rounded-xl p-3 border border-white/5">
                        <span className="text-xs text-neutral-500 uppercase tracking-wider">Operation</span>
                        <p className="text-white font-mono mt-1 text-sm">{status.current_task.operation}</p>
                    </div>
                    <div className="bg-black/20 rounded-xl p-3 border border-white/5">
                        <span className="text-xs text-neutral-500 uppercase tracking-wider">Job ID</span>
                        <p className="text-white font-mono mt-1 text-sm">{status.current_task.job_id?.slice(0, 8) || 'N/A'}</p>
                    </div>
                    <div className="bg-black/20 rounded-xl p-3 border border-white/5">
                        <span className="text-xs text-neutral-500 uppercase tracking-wider">Elapsed</span>
                        <p className="text-primary-300 font-mono mt-1 text-sm">{Math.round(status.current_task.elapsed_seconds || 0)}s</p>
                    </div>
                </div>
            </div>
          </div>
        )}

        {/* Stats grid */}
        <div className="grid grid-cols-2 gap-4">
          {/* Earnings */}
          <div className="glass-card rounded-2xl p-5 group hover:bg-surface/80">
            <div className="flex items-center gap-2 mb-3">
              <div className="p-1.5 rounded-lg bg-accent-500/10 text-accent-400 group-hover:scale-110 transition-transform">
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8c-1.657 0-3 .895-3 2s1.343 2 3 2 3 .895 3 2-1.343 2-3 2m0-8c1.11 0 2.08.402 2.599 1M12 8V7m0 1v8m0 0v1m0-1c-1.11 0-2.08-.402-2.599-1M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <span className="text-xs font-medium text-neutral-400 uppercase tracking-wider">Earnings</span>
            </div>
            <p className="text-2xl font-bold text-white font-mono tracking-tight group-hover:text-glow transition-all">
              {formatEarnings(status?.earnings || 0)}
            </p>
          </div>

          {/* Tasks */}
          <div className="glass-card rounded-2xl p-5 group hover:bg-surface/80">
            <div className="flex items-center gap-2 mb-3">
             <div className="p-1.5 rounded-lg bg-primary-500/10 text-primary-400 group-hover:scale-110 transition-transform">
                 <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4" />
                </svg>
              </div>
              <span className="text-xs font-medium text-neutral-400 uppercase tracking-wider">Tasks</span>
            </div>
            <p className="text-2xl font-bold text-white font-mono tracking-tight">
              {status?.jobs_completed || 0}
            </p>
            <p className="text-[10px] text-neutral-500 mt-1 font-mono">
              {Object.keys(tasksByJob).length} JOBS
            </p>
          </div>

          {/* Total FLOPS */}
          <div className="glass-card rounded-2xl p-5 group hover:bg-surface/80">
            <div className="flex items-center gap-2 mb-3">
              <div className="p-1.5 rounded-lg bg-amber-500/10 text-amber-400 group-hover:scale-110 transition-transform">
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
                </svg>
              </div>
              <span className="text-xs font-medium text-neutral-400 uppercase tracking-wider">Compute</span>
            </div>
            <p className="text-xl font-bold text-white font-mono tracking-tight truncate">
              {formatFlops(totalFlops)}
            </p>
            <p className="text-[10px] text-neutral-500 mt-1 font-mono truncate">
              AVG: {formatFlops(avgFlopsPerTask)}/TASK
            </p>
          </div>

          {/* Uptime */}
          <div className="glass-card rounded-2xl p-5 group hover:bg-surface/80">
            <div className="flex items-center gap-2 mb-3">
              <div className="p-1.5 rounded-lg bg-secondary-500/10 text-secondary-400 group-hover:scale-110 transition-transform">
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <span className="text-xs font-medium text-neutral-400 uppercase tracking-wider">Uptime</span>
            </div>
            <p className="text-xl font-bold text-white font-mono tracking-tight">
              {formatUptime(status?.uptime_seconds || 0)}
            </p>
            <p className="text-[10px] text-neutral-500 mt-1 font-mono uppercase">
              {status?.backend_type || 'N/A'}
            </p>
          </div>
        </div>

        {/* Accelerator info */}
        {status?.accelerator && (
          <div className={clsx("glass-card rounded-2xl p-5 border transition-colors duration-300",
            status.accelerator.active 
              ? "border-primary-500/30 bg-primary-500/5" 
              : status.mlx_available 
                ? "border-amber-500/30 bg-amber-500/5"
                : "border-white/5"
          )}>
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-xs font-bold text-neutral-400 uppercase tracking-wider">Accelerator</h3>
              {status.mlx_available && (
                <span className={clsx("text-[10px] px-2 py-0.5 rounded-full font-mono border",
                  status.mlx_active 
                    ? "bg-primary-500/10 text-primary-400 border-primary-500/20" 
                    : "bg-amber-500/10 text-amber-400 border-amber-500/20"
                )}>
                  GPU {status.mlx_active ? 'ACTIVE' : 'IDLE'}
                </span>
              )}
            </div>
            <div className="space-y-3 text-sm">
              <div className="flex justify-between items-center">
                <span className="text-neutral-500">Device</span>
                <span className={clsx("font-medium", status.accelerator.active ? "text-primary-300" : "text-neutral-300")}>
                  {status.accelerator.name}
                </span>
              </div>
              {status.accelerator.active && status.accelerator.total_memory_gb > 0 && (
                <div className="space-y-2">
                  <div className="flex justify-between text-xs">
                    <span className="text-neutral-500">Unified Memory</span>
                    <span className="text-neutral-300 font-mono">
                      {status.accelerator.used_memory_gb.toFixed(1)} / {status.accelerator.total_memory_gb.toFixed(1)} GB
                    </span>
                  </div>
                  {/* Memory bar */}
                  <div className="h-1.5 bg-dark-800 rounded-full overflow-hidden border border-white/5">
                    <div 
                      className={clsx("h-full rounded-full transition-all duration-500",
                        status.accelerator.memory_pressure === 'critical' ? "bg-red-500 shadow-[0_0_10px_rgba(239,68,68,0.5)]" :
                        status.accelerator.memory_pressure === 'high' ? "bg-amber-500 shadow-[0_0_10px_rgba(245,158,11,0.5)]" :
                        "bg-primary-500 shadow-[0_0_10px_rgba(0,240,255,0.5)]"
                      )}
                      style={{ 
                        width: `${Math.min(100, (status.accelerator.used_memory_gb / status.accelerator.total_memory_gb) * 100)}%` 
                      }}
                    />
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Hardware info */}
        {hardware && (
          <div className="glass-card rounded-2xl p-5">
            <h3 className="text-xs font-bold text-neutral-400 uppercase tracking-wider mb-4">Hardware Specs</h3>
            <div className="space-y-3 text-sm">
              <div className="flex justify-between border-b border-white/5 pb-2">
                <span className="text-neutral-500">Platform</span>
                <span className="text-white font-mono text-xs">{hardware.platform}</span>
              </div>
              <div className="flex justify-between border-b border-white/5 pb-2">
                <span className="text-neutral-500">System Memory</span>
                <span className="text-white font-mono text-xs">{hardware.total_memory_gb.toFixed(1)} GB</span>
              </div>
              {hardware.benchmark && (
                <div className="flex justify-between">
                  <span className="text-neutral-500">Compute Budget</span>
                  <span className="text-accent-400 font-mono text-xs">
                    {hardware.benchmark.compute_budget.toFixed(2)}x
                  </span>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Task History */}
        {status?.task_history && status.task_history.length > 0 && (
          <div className="glass-card rounded-2xl p-5">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-xs font-bold text-neutral-400 uppercase tracking-wider">
                Recent Activity ({status.task_history.length})
              </h3>
              {status.task_history.length > 5 && (
                <button
                  onClick={() => setShowAllTasks(!showAllTasks)}
                  className="text-[10px] text-primary-400 hover:text-primary-300 uppercase tracking-wider transition-colors"
                >
                  {showAllTasks ? 'Show Less' : 'View All'}
                </button>
              )}
            </div>
            <div className="space-y-2 max-h-80 overflow-y-auto custom-scrollbar pr-2">
              {displayedTasks.map((task) => (
                <div 
                  key={task.task_id} 
                  className={clsx("p-3 rounded-xl border transition-all duration-300",
                    task.success 
                      ? "bg-white/5 border-white/5 hover:bg-white/10 hover:border-primary-500/20" 
                      : "bg-red-500/5 border-red-500/10 hover:bg-red-500/10"
                  )}
                >
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <span className={clsx("w-1.5 h-1.5 rounded-full", task.success ? "bg-emerald-400 shadow-[0_0_5px_rgba(52,211,153,0.5)]" : "bg-red-400")} />
                      <span className="text-xs font-bold text-white uppercase tracking-wider">
                        {task.operation}
                      </span>
                    </div>
                    <span className="text-[10px] text-neutral-500 font-mono">
                      {formatDate(task.completed_at)}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[10px] font-mono text-neutral-400">
                    <div className="flex justify-between">
                        <span>FLOPS:</span>
                        <span className="text-primary-300">{formatFlops(task.flops)}</span>
                    </div>
                     <div className="flex justify-between">
                        <span>TIME:</span>
                        <span className="text-white">{formatTime(task.compute_time_ms)}</span>
                    </div>
                  </div>
                  {task.error_message && (
                    <p className="mt-2 text-[10px] text-red-400 truncate bg-red-500/5 p-1 rounded border border-red-500/10">
                      {task.error_message}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Empty state */}
        {(!status?.task_history || status.task_history.length === 0) && isRunning && (
          <div className="glass-card rounded-2xl p-8 text-center border-dashed border-white/10">
            <div className="w-12 h-12 mx-auto rounded-full bg-white/5 flex items-center justify-center mb-3 animate-pulse">
                <svg className="w-6 h-6 text-neutral-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M13 10V3L4 14h7v7l9-11h-7z" />
                </svg>
            </div>
            <p className="text-neutral-400 text-sm">Awaiting Tasks from Mesh</p>
            <p className="text-neutral-600 text-xs mt-1 font-mono">Workers are assigned automatically</p>
          </div>
        )}
      </div>
    </div>
  );
}
