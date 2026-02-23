"use client";

import { useEffect, useState } from "react";
import { 
  Server, 
  Wifi, 
  Shield, 
  Cpu, 
  Activity, 
  Clock, 
  DollarSign,
  Zap,
  RefreshCw,
  ChevronDown,
  ChevronUp,
  CheckCircle2,
  XCircle,
  Network,
  Grid3X3
} from "lucide-react";
import { api } from "@/lib/api";

interface TaskHistory {
  id: string;
  jobId: string;
  operation: string;
  status: string;
  computeSeconds: number | null;
  costUsd: string | null;
  completedAt: string | null;
}

interface MeshSession {
  sessionId: string;
  jobId: string;
  sessionStatus: string;
  tpGroupIndex: number;
  tpRank: number;
  dpRank: number;
  tpGroupSize: number;
  dpGroupCount: number;
  currentEpoch: number;
  currentStep: number;
  totalSteps: number;
  modelArchitecture?: string;
}

interface Worker {
  id: string;
  name: string;
  backendType: string;
  deviceName?: string;
  memoryGb?: number;
  computeBudget?: number;
  status: string;
  reputationScore: number;
  tasksCompleted: number;
  totalEarnedUsd: string;
  pendingPayoutUsd?: string;
  lastHeartbeat?: string;
  createdAt: string;
  taskHistory?: TaskHistory[];
  meshSession?: MeshSession | null;
}

export default function WorkersPage() {
  const [workers, setWorkers] = useState<Worker[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [expandedWorker, setExpandedWorker] = useState<string | null>(null);

    const fetchWorkers = async () => {
      try {
      const response = await api.get<{ workers: Worker[] }>('/workers?includeTaskHistory=true&includeMeshInfo=true');
        setWorkers(response.workers);
      setError("");
      } catch (err: any) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };

  useEffect(() => {
    fetchWorkers();
    const interval = setInterval(fetchWorkers, 5000);
    return () => clearInterval(interval);
  }, []);

  const getStatusColor = (status: string) => {
    switch (status) {
      case "online": return "bg-green-500/10 text-green-500 border-green-500/30";
      case "busy": return "bg-blue-500/10 text-blue-500 border-blue-500/30";
      case "offline": return "bg-gray-500/10 text-gray-500 border-gray-500/30";
      default: return "bg-gray-500/10 text-gray-500 border-gray-500/30";
    }
  };

  const formatEarnings = (amount: string | number) => {
    const num = typeof amount === 'string' ? parseFloat(amount) : amount;
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD',
      minimumFractionDigits: 4,
    }).format(num || 0);
  };

  const formatTime = (seconds: number | null) => {
    if (!seconds) return "-";
    if (seconds < 1) return `${(seconds * 1000).toFixed(0)}ms`;
    return `${seconds.toFixed(2)}s`;
  };

  const formatDate = (dateStr: string | null) => {
    if (!dateStr) return "-";
    return new Date(dateStr).toLocaleString([], {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  const timeSince = (dateStr: string | null) => {
    if (!dateStr) return "Never";
    const seconds = Math.floor((Date.now() - new Date(dateStr).getTime()) / 1000);
    if (seconds < 60) return `${seconds}s ago`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
    if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
    return `${Math.floor(seconds / 86400)}d ago`;
  };

  // Summary stats
  const stats = {
    total: workers.length,
    online: workers.filter(w => w.status === 'online' || w.status === 'busy').length,
    totalTasks: workers.reduce((sum, w) => sum + (w.tasksCompleted || 0), 0),
    totalEarnings: workers.reduce((sum, w) => sum + parseFloat(w.totalEarnedUsd || '0'), 0),
    inMesh: workers.filter(w => w.meshSession).length,
  };

  if (loading && workers.length === 0) {
    return (
      <div className="flex items-center justify-center h-64">
        <RefreshCw className="h-8 w-8 animate-spin text-primary" />
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <div className="flex items-center justify-between mb-6">
      <div>
          <h2 className="text-3xl font-bold tracking-tight glow-text">Workers</h2>
          <p className="text-muted-foreground">Monitor your compute nodes and their performance.</p>
        </div>
        <button 
          onClick={fetchWorkers}
          className="flex items-center gap-2 px-4 py-2 rounded-lg border border-white/10 bg-white/5 hover:bg-white/10 text-white transition-colors shadow-sm backdrop-blur-sm"
        >
          <RefreshCw className="h-4 w-4" />
          Refresh
        </button>
      </div>

      {/* Stats Cards */}
      <div className="grid grid-cols-5 gap-4">
        <div className="rounded-xl border border-white/10 bg-card/50 backdrop-blur-sm p-5 hover:bg-card/80 transition-colors">
          <div className="flex items-center gap-2 text-muted-foreground mb-2">
            <Server className="h-4 w-4" />
            <span className="text-xs font-medium uppercase tracking-wider">Total Workers</span>
          </div>
          <p className="text-3xl font-bold text-white">{stats.total}</p>
        </div>
        <div className="rounded-xl border border-white/10 bg-card/50 backdrop-blur-sm p-5 hover:bg-card/80 transition-colors">
          <div className="flex items-center gap-2 text-green-400 mb-2">
            <Activity className="h-4 w-4" />
            <span className="text-xs font-medium uppercase tracking-wider">Online</span>
          </div>
          <p className="text-3xl font-bold text-white">{stats.online}</p>
        </div>
        <div className="rounded-xl border border-white/10 bg-card/50 backdrop-blur-sm p-5 hover:bg-card/80 transition-colors">
          <div className="flex items-center gap-2 text-primary mb-2">
            <Network className="h-4 w-4" />
            <span className="text-xs font-medium uppercase tracking-wider">In Mesh</span>
          </div>
          <p className="text-3xl font-bold text-white">{stats.inMesh}</p>
        </div>
        <div className="rounded-xl border border-white/10 bg-card/50 backdrop-blur-sm p-5 hover:bg-card/80 transition-colors">
          <div className="flex items-center gap-2 text-cyan-400 mb-2">
            <Zap className="h-4 w-4" />
            <span className="text-xs font-medium uppercase tracking-wider">Tasks Completed</span>
          </div>
          <p className="text-3xl font-bold text-white">{stats.totalTasks}</p>
        </div>
        <div className="rounded-xl border border-white/10 bg-card/50 backdrop-blur-sm p-5 hover:bg-card/80 transition-colors">
          <div className="flex items-center gap-2 text-amber-400 mb-2">
            <DollarSign className="h-4 w-4" />
            <span className="text-xs font-medium uppercase tracking-wider">Total Earned</span>
          </div>
          <p className="text-3xl font-bold text-white">{formatEarnings(stats.totalEarnings)}</p>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-lg bg-destructive/15 text-destructive text-sm">
              Error loading workers: {error}
          </div>
      )}

      {/* Workers Grid */}
      <div className="space-y-4">
        {workers.map((worker) => {
          const isExpanded = expandedWorker === worker.id;
          
          return (
            <div 
              key={worker.id} 
              className="rounded-xl border border-white/10 bg-card/30 backdrop-blur-sm overflow-hidden transition-all hover:bg-card/50 hover:border-white/20"
            >
              {/* Worker Header */}
              <div 
                className="p-6 cursor-pointer"
                onClick={() => setExpandedWorker(isExpanded ? null : worker.id)}
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-4">
                    <div className={`p-3 rounded-xl ${
                      worker.meshSession 
                        ? 'bg-primary/10 shadow-[0_0_10px_rgba(46,154,255,0.2)]' 
                        : worker.status === 'online' || worker.status === 'busy' 
                        ? 'bg-green-500/10 shadow-[0_0_10px_rgba(34,197,94,0.1)]' 
                        : 'bg-white/5'
                    }`}>
                      {worker.meshSession ? (
                        <Network className="h-6 w-6 text-primary" />
                      ) : (
                        <Server className={`h-6 w-6 ${
                          worker.status === 'online' || worker.status === 'busy'
                            ? 'text-green-400'
                            : 'text-muted-foreground'
                        }`} />
                      )}
                        </div>
                        <div>
                      <div className="flex items-center gap-3">
                        <h3 className="font-bold text-white">{worker.name || "Unnamed Worker"}</h3>
                        <div className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wide ${getStatusColor(worker.status)}`}>
                          {worker.status}
                        </div>
                        {worker.meshSession && (
                          <div className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-primary/10 border border-primary/20">
                            <Grid3X3 className="h-3 w-3 text-primary" />
                            <span className="text-[10px] font-bold text-primary">
                              TP{worker.meshSession.tpGroupSize}×DP{worker.meshSession.dpGroupCount}
                            </span>
                          </div>
                        )}
                      </div>
                      <p className="text-sm text-muted-foreground font-mono mt-0.5 opacity-70">{worker.id.substring(0, 16)}...</p>
                    </div>
                  </div>
                  
                  <div className="flex items-center gap-8">
                    {worker.meshSession && (
                      <div className="text-right">
                        <p className="text-xs text-muted-foreground uppercase tracking-wider mb-0.5">Mesh Position</p>
                        <p className="font-mono text-primary">
                          G{worker.meshSession.tpGroupIndex} R{worker.meshSession.tpRank}
                        </p>
                      </div>
                    )}
                    <div className="text-right">
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-0.5">Tasks</p>
                      <p className="font-bold text-white">{worker.tasksCompleted}</p>
                    </div>
                    <div className="text-right">
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-0.5">Earned</p>
                      <p className="font-bold text-green-400">{formatEarnings(worker.totalEarnedUsd)}</p>
                    </div>
                    <div className="text-right">
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-0.5">Last Seen</p>
                      <p className="font-medium text-white">{timeSince(worker.lastHeartbeat || null)}</p>
                    </div>
                    {isExpanded ? (
                      <ChevronUp className="h-5 w-5 text-muted-foreground" />
                    ) : (
                      <ChevronDown className="h-5 w-5 text-muted-foreground" />
                    )}
                  </div>
                    </div>
                </div>

              {/* Expanded Details */}
              {isExpanded && (
                <div className="border-t border-white/5 bg-black/20">
                  {/* Mesh Session Info */}
                  {worker.meshSession && (
                    <div className="p-6 border-b border-white/5">
                      <div className="flex items-center gap-2 mb-4">
                        <Network className="h-4 w-4 text-primary" />
                        <h4 className="font-bold text-white">Active Mesh Session</h4>
                        <span className={`text-[10px] font-bold uppercase px-2 py-0.5 rounded ${
                          worker.meshSession.sessionStatus === 'active' 
                            ? 'bg-green-500/10 text-green-400 border border-green-500/20' 
                            : 'bg-amber-500/10 text-amber-400 border border-amber-500/20'
                        }`}>
                          {worker.meshSession.sessionStatus}
                        </span>
                      </div>
                      
                      <div className="grid grid-cols-5 gap-4">
                        <div className="rounded-lg bg-white/5 p-3 border border-white/10">
                          <p className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">Mesh Config</p>
                          <p className="font-bold text-primary text-lg">
                            {worker.meshSession.tpGroupSize} × {worker.meshSession.dpGroupCount}
                          </p>
                          <p className="text-[10px] text-muted-foreground">TP × DP</p>
                        </div>
                        <div className="rounded-lg bg-white/5 p-3 border border-white/10">
                          <p className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">Position</p>
                          <p className="font-bold text-white text-lg">
                            G{worker.meshSession.tpGroupIndex} R{worker.meshSession.tpRank}
                          </p>
                          <p className="text-[10px] text-muted-foreground">Group / Rank</p>
                        </div>
                        <div className="rounded-lg bg-white/5 p-3 border border-white/10">
                          <p className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">DP Rank</p>
                          <p className="font-bold text-white text-lg">{worker.meshSession.dpRank}</p>
                          <p className="text-[10px] text-muted-foreground">Data Parallel</p>
                        </div>
                        <div className="rounded-lg bg-white/5 p-3 border border-white/10">
                          <p className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">Progress</p>
                          <p className="font-bold text-white text-lg">
                            E{worker.meshSession.currentEpoch} S{worker.meshSession.currentStep}
                          </p>
                          <p className="text-[10px] text-muted-foreground">Epoch / Step</p>
                        </div>
                        <div className="rounded-lg bg-white/5 p-3 border border-white/10">
                          <p className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">Model</p>
                          <p className="font-medium text-white truncate">
                            {worker.meshSession.modelArchitecture || 'Unknown'}
                          </p>
                          <p className="text-[10px] text-muted-foreground font-mono truncate">
                            {worker.meshSession.jobId.slice(0, 8)}...
                          </p>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Worker Details Grid */}
                  <div className="p-6 grid grid-cols-4 gap-6">
                    <div>
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Backend</p>
                      <p className="font-medium text-white uppercase">{worker.backendType}</p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Device</p>
                      <p className="font-medium text-white">{worker.deviceName || 'Unknown'}</p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Memory</p>
                      <p className="font-medium text-white">{worker.memoryGb ? `${worker.memoryGb.toFixed(1)} GB` : '-'}</p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Reputation</p>
                      <p className="font-medium text-white">{worker.reputationScore}/100</p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Compute Budget</p>
                      <p className="font-medium text-white">{worker.computeBudget?.toFixed(2) || '1.00'}x</p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Pending Payout</p>
                      <p className="font-medium text-amber-400">{formatEarnings(worker.pendingPayoutUsd || '0')}</p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Registered</p>
                      <p className="font-medium text-white">{formatDate(worker.createdAt)}</p>
                        </div>
                    <div>
                      <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Worker ID</p>
                      <p className="font-mono text-xs text-white/70">{worker.id}</p>
                    </div>
                  </div>

                  {/* Task History */}
                  {worker.taskHistory && worker.taskHistory.length > 0 && (
                    <div className="border-t border-border">
                      <div className="p-4 bg-secondary/5">
                        <h4 className="font-medium mb-4">Recent Task History</h4>
                        <div className="space-y-2 max-h-64 overflow-y-auto">
                          {worker.taskHistory.slice(0, 10).map((task) => (
                            <div 
                              key={task.id}
                              className={`flex items-center justify-between p-3 rounded-lg ${
                                task.status === 'completed' 
                                  ? 'bg-green-500/5 border border-green-500/20' 
                                  : 'bg-red-500/5 border border-red-500/20'
                              }`}
                            >
                              <div className="flex items-center gap-3">
                                {task.status === 'completed' ? (
                                  <CheckCircle2 className="h-4 w-4 text-green-500" />
                                ) : (
                                  <XCircle className="h-4 w-4 text-red-500" />
                                )}
                                <div>
                                  <p className="font-medium text-sm">{task.operation}</p>
                                  <p className="text-xs text-muted-foreground font-mono">
                                    Job: {task.jobId.substring(0, 8)}...
                                  </p>
                                </div>
                              </div>
                              <div className="flex items-center gap-6 text-sm">
                                <div className="text-right">
                                  <p className="text-muted-foreground text-xs">Time</p>
                                  <p>{formatTime(task.computeSeconds)}</p>
                                </div>
                                <div className="text-right">
                                  <p className="text-muted-foreground text-xs">Earned</p>
                                  <p className="text-green-500">{formatEarnings(task.costUsd || '0')}</p>
                                </div>
                                <div className="text-right w-24">
                                  <p className="text-muted-foreground text-xs">Completed</p>
                                  <p>{formatDate(task.completedAt)}</p>
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                        {worker.taskHistory.length > 10 && (
                          <p className="text-center text-sm text-muted-foreground mt-3">
                            Showing 10 of {worker.taskHistory.length} tasks
                          </p>
                    )}
                        </div>
                    </div>
                  )}

                  {(!worker.taskHistory || worker.taskHistory.length === 0) && (
                    <div className="p-8 text-center text-muted-foreground bg-secondary/5">
                      <Zap className="h-8 w-8 mx-auto mb-2 opacity-50" />
                      <p>No tasks completed yet</p>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
        
        {workers.length === 0 && !loading && (
          <div className="rounded-xl border border-border bg-card p-12 text-center">
            <Server className="h-12 w-12 mx-auto text-muted-foreground mb-4" />
            <h3 className="font-semibold mb-2">No Workers Registered</h3>
            <p className="text-muted-foreground text-sm">
              Start the Distensor Desktop app and enable the worker to see it here.
            </p>
             </div>
        )}
      </div>
    </div>
  );
}
