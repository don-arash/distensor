"use client";

import { useEffect, useState } from "react";
import { 
  Activity, 
  Clock, 
  CheckCircle2, 
  XCircle, 
  AlertCircle, 
  Loader2,
  MoreVertical,
  StopCircle,
  Trash2,
  Eye,
  RefreshCw,
  Zap,
  DollarSign,
  Network,
  Grid3X3,
  Users,
  Cpu
} from "lucide-react";
import { api } from "@/lib/api";

interface TaskSummary {
  total: number;
  pending: number;
  assigned: number;
  completed: number;
  failed: number;
}

interface TopologyWorker {
  workerId: string;
  workerKey?: string;
  tpRank: number;
  dpRank: number;
  status: string;
  computeBudget: number;
  batchSizeShare?: number;
}

interface TPGroup {
  index: number;
  workers: TopologyWorker[];
  totalBudget: number;
}

interface MeshInfo {
  sessionId: string;
  status: string;
  tpGroupSize: number;
  dpGroupCount: number;
  totalWorkers: number;
  currentEpoch: number;
  currentStep: number;
  startedAt?: string;
  completedAt?: string;
  topology?: {
    tpGroups: TPGroup[];
    ringTopology?: any;
  };
}

interface Job {
  id: string;
  status: string;
  epochs: number;
  currentEpoch: number;
  estimatedCostUsd: string;
  actualCostUsd?: string;
  createdAt: string;
  startedAt?: string;
  completedAt?: string;
  modelSpec?: {
    architecture: string;
    config?: Record<string, any>;
  };
  dataSpec?: {
    source_type: string;
  };
  tasks?: TaskSummary;
  workerIds?: string[];
  mesh?: MeshInfo | null;
}

export default function JobsPage() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedJob, setSelectedJob] = useState<string | null>(null);
  const [actionLoading, setActionLoading] = useState<string | null>(null);
  const [expandedJob, setExpandedJob] = useState<string | null>(null);

    const fetchJobs = async () => {
      try {
      const response = await api.get<{ jobs: Job[] }>('/jobs?limit=50');
        setJobs(response.jobs);
      setError("");
      } catch (err: any) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };

  useEffect(() => {
    fetchJobs();
    const interval = setInterval(fetchJobs, 5000);
    return () => clearInterval(interval);
  }, []);

  const handleCancelJob = async (jobId: string) => {
    if (!confirm('Are you sure you want to cancel this job?')) return;
    
    setActionLoading(jobId);
    try {
      await api.post(`/jobs/${jobId}/cancel`, {});
      await fetchJobs();
    } catch (err: any) {
      alert(`Failed to cancel job: ${err.message}`);
    } finally {
      setActionLoading(null);
    }
  };

  const handleDeleteJob = async (jobId: string) => {
    if (!confirm('Are you sure you want to delete this job? This cannot be undone.')) return;
    
    setActionLoading(jobId);
    try {
      await api.delete(`/jobs/${jobId}`);
      await fetchJobs();
    } catch (err: any) {
      alert(`Failed to delete job: ${err.message}`);
    } finally {
      setActionLoading(null);
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case "running":
        return <Activity className="h-4 w-4 text-blue-500 animate-pulse" />;
      case "completed":
        return <CheckCircle2 className="h-4 w-4 text-green-500" />;
      case "failed":
        return <XCircle className="h-4 w-4 text-red-500" />;
      case "cancelled":
        return <StopCircle className="h-4 w-4 text-orange-500" />;
      case "pending":
        return <Loader2 className="h-4 w-4 text-yellow-500 animate-spin" />;
      default:
        return <AlertCircle className="h-4 w-4 text-gray-500" />;
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case "running": return "bg-blue-500/10 text-blue-500 border-blue-500/20";
      case "completed": return "bg-green-500/10 text-green-500 border-green-500/20";
      case "failed": return "bg-red-500/10 text-red-500 border-red-500/20";
      case "cancelled": return "bg-orange-500/10 text-orange-500 border-orange-500/20";
      case "pending": return "bg-yellow-500/10 text-yellow-500 border-yellow-500/20";
      default: return "bg-gray-500/10 text-gray-500 border-gray-500/20";
    }
  };

  const calculateDuration = (start?: string, end?: string) => {
    if (!start) return "-";
    const startTime = new Date(start).getTime();
    const endTime = end ? new Date(end).getTime() : Date.now();
    const diffInSeconds = Math.floor((endTime - startTime) / 1000);
    
    const hours = Math.floor(diffInSeconds / 3600);
    const minutes = Math.floor((diffInSeconds % 3600) / 60);
    const seconds = diffInSeconds % 60;
    
    if (hours > 0) return `${hours}h ${minutes}m ${seconds}s`;
    if (minutes > 0) return `${minutes}m ${seconds}s`;
    return `${seconds}s`;
  };

  const formatDate = (dateStr: string) => {
    const date = new Date(dateStr);
    return date.toLocaleString([], {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  // Summary stats
  const stats = {
    total: jobs.length,
    running: jobs.filter(j => j.status === 'running').length,
    completed: jobs.filter(j => j.status === 'completed').length,
    failed: jobs.filter(j => ['failed', 'cancelled'].includes(j.status)).length,
  };

  if (loading && jobs.length === 0) {
    return (
      <div className="flex items-center justify-center h-64">
        <Loader2 className="h-8 w-8 animate-spin text-primary" />
      </div>
    );
  }

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex items-center justify-between">
      <div>
        <h2 className="text-3xl font-bold tracking-tight">Jobs</h2>
        <p className="text-muted-foreground">Manage and monitor your training jobs.</p>
        </div>
        <button 
          onClick={fetchJobs}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-secondary hover:bg-secondary/80 transition-colors"
        >
          <RefreshCw className="h-4 w-4" />
          Refresh
        </button>
      </div>

      {/* Stats Cards */}
      <div className="grid grid-cols-4 gap-4">
        <div className="rounded-xl border border-border bg-card p-4">
          <div className="flex items-center gap-2 text-muted-foreground mb-1">
            <Activity className="h-4 w-4" />
            <span className="text-sm">Total Jobs</span>
          </div>
          <p className="text-2xl font-bold">{stats.total}</p>
        </div>
        <div className="rounded-xl border border-border bg-card p-4">
          <div className="flex items-center gap-2 text-blue-500 mb-1">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span className="text-sm">Running</span>
          </div>
          <p className="text-2xl font-bold">{stats.running}</p>
        </div>
        <div className="rounded-xl border border-border bg-card p-4">
          <div className="flex items-center gap-2 text-green-500 mb-1">
            <CheckCircle2 className="h-4 w-4" />
            <span className="text-sm">Completed</span>
          </div>
          <p className="text-2xl font-bold">{stats.completed}</p>
        </div>
        <div className="rounded-xl border border-border bg-card p-4">
          <div className="flex items-center gap-2 text-red-500 mb-1">
            <XCircle className="h-4 w-4" />
            <span className="text-sm">Failed</span>
          </div>
          <p className="text-2xl font-bold">{stats.failed}</p>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-lg bg-destructive/15 text-destructive text-sm">
              Error loading jobs: {error}
          </div>
      )}

      {/* Jobs Table */}
      <div className="rounded-xl border border-border bg-card overflow-hidden">
          <table className="w-full text-left text-sm">
          <thead className="bg-secondary/50">
            <tr className="text-muted-foreground">
              <th className="px-6 py-4 font-medium">Job</th>
              <th className="px-6 py-4 font-medium">Status</th>
              <th className="px-6 py-4 font-medium">Progress</th>
              <th className="px-6 py-4 font-medium">Mesh</th>
              <th className="px-6 py-4 font-medium">Tasks</th>
              <th className="px-6 py-4 font-medium">Cost</th>
              <th className="px-6 py-4 font-medium">Duration</th>
              <th className="px-6 py-4 font-medium">Created</th>
              <th className="px-6 py-4 font-medium w-20">Actions</th>
              </tr>
            </thead>
          <tbody className="divide-y divide-border">
              {jobs.map((job) => {
                  const progress = job.epochs > 0 ? Math.round(((job.currentEpoch || 0) / job.epochs) * 100) : 0;
              const isExpanded = expandedJob === job.id;
                  
                  return (
                <>
                  <tr 
                    key={job.id} 
                    className={`hover:bg-secondary/30 transition-colors ${isExpanded ? 'bg-secondary/20' : ''}`}
                  >
                    <td className="px-6 py-4">
                      <button 
                        onClick={() => setExpandedJob(isExpanded ? null : job.id)}
                        className="text-left"
                      >
                        <p className="font-medium font-mono">{job.id.substring(0, 8)}...</p>
                        <p className="text-xs text-muted-foreground mt-0.5">
                          {job.modelSpec?.architecture || 'Unknown model'}
                        </p>
                      </button>
                    </td>
                    <td className="px-6 py-4">
                      <div className={`inline-flex items-center gap-2 px-2.5 py-1 rounded-full border ${getStatusColor(job.status)}`}>
                      {getStatusIcon(job.status)}
                        <span className="text-xs font-medium capitalize">{job.status}</span>
                    </div>
                  </td>
                    <td className="px-6 py-4">
                      <div className="flex items-center gap-3">
                        <div className="h-2 w-24 rounded-full bg-secondary overflow-hidden">
                          <div 
                            className={`h-2 rounded-full transition-all duration-500 ${
                              job.status === 'completed' ? 'bg-green-500' :
                              job.status === 'failed' ? 'bg-red-500' :
                              'bg-primary'
                            }`} 
                            style={{ width: `${progress}%` }} 
                          />
                        </div>
                        <span className="text-muted-foreground w-12">
                          {job.currentEpoch || 0}/{job.epochs}
                        </span>
                      </div>
                    </td>
                    <td className="px-6 py-4">
                      {job.mesh ? (
                        <div className="flex items-center gap-2">
                          <div className="flex items-center gap-1 px-2 py-1 rounded bg-primary/10 border border-primary/20">
                            <Grid3X3 className="h-3 w-3 text-primary" />
                            <span className="text-xs font-medium text-primary">
                              {job.mesh.tpGroupSize}×{job.mesh.dpGroupCount}
                            </span>
                          </div>
                          <div className="flex items-center gap-1 text-xs text-muted-foreground">
                            <Users className="h-3 w-3" />
                            <span>{job.mesh.totalWorkers}</span>
                          </div>
                        </div>
                      ) : (
                        <span className="text-muted-foreground text-xs">No mesh</span>
                      )}
                    </td>
                    <td className="px-6 py-4">
                      {job.tasks ? (
                        <div className="text-xs">
                          <span className="text-green-500">{job.tasks.completed}</span>
                          <span className="text-muted-foreground"> / {job.tasks.total}</span>
                          {job.tasks.assigned > 0 && (
                            <span className="text-blue-500 ml-1">({job.tasks.assigned} running)</span>
                          )}
                        </div>
                      ) : (
                        <span className="text-muted-foreground">-</span>
                      )}
                    </td>
                    <td className="px-6 py-4">
                      <div className="flex items-center gap-1">
                        <DollarSign className="h-3 w-3 text-muted-foreground" />
                        <span>
                          {job.actualCostUsd 
                            ? parseFloat(job.actualCostUsd).toFixed(4)
                            : parseFloat(job.estimatedCostUsd || "0").toFixed(4)
                          }
                        </span>
                    </div>
                  </td>
                    <td className="px-6 py-4">
                      <div className="flex items-center gap-2 text-muted-foreground">
                    <Clock className="h-4 w-4" />
                    {calculateDuration(job.startedAt, job.completedAt)}
                      </div>
                    </td>
                    <td className="px-6 py-4 text-muted-foreground">
                      {formatDate(job.createdAt)}
                    </td>
                    <td className="px-6 py-4">
                      <div className="flex items-center gap-1">
                        {actionLoading === job.id ? (
                          <Loader2 className="h-4 w-4 animate-spin" />
                        ) : (
                          <>
                            <button
                              onClick={() => setExpandedJob(isExpanded ? null : job.id)}
                              className="p-2 rounded hover:bg-secondary transition-colors"
                              title="View details"
                            >
                              <Eye className="h-4 w-4 text-muted-foreground" />
                            </button>
                            {job.status === 'running' && (
                              <button
                                onClick={() => handleCancelJob(job.id)}
                                className="p-2 rounded hover:bg-orange-500/10 transition-colors"
                                title="Cancel job"
                              >
                                <StopCircle className="h-4 w-4 text-orange-500" />
                              </button>
                            )}
                            {['completed', 'failed', 'cancelled'].includes(job.status) && (
                              <button
                                onClick={() => handleDeleteJob(job.id)}
                                className="p-2 rounded hover:bg-red-500/10 transition-colors"
                                title="Delete job"
                              >
                                <Trash2 className="h-4 w-4 text-red-500" />
                              </button>
                            )}
                          </>
                        )}
                      </div>
                  </td>
                  </tr>
                  {/* Expanded details */}
                  {isExpanded && (
                    <tr key={`${job.id}-details`}>
                      <td colSpan={9} className="px-6 py-4 bg-secondary/10">
                        <div className="grid grid-cols-3 gap-6">
                          <div>
                            <h4 className="text-sm font-medium mb-2">Model</h4>
                            <div className="text-xs space-y-1 text-muted-foreground">
                              <p>Architecture: <span className="text-foreground">{job.modelSpec?.architecture}</span></p>
                              {job.modelSpec?.config && (
                                <>
                                  <p>Input: <span className="text-foreground">{job.modelSpec.config.input_dim}</span></p>
                                  <p>Hidden: <span className="text-foreground">{job.modelSpec.config.hidden_dim}</span></p>
                                  <p>Output: <span className="text-foreground">{job.modelSpec.config.output_dim}</span></p>
                                </>
                              )}
                            </div>
                          </div>
                          <div>
                            <h4 className="text-sm font-medium mb-2">Data</h4>
                            <div className="text-xs space-y-1 text-muted-foreground">
                              <p>Source: <span className="text-foreground">{job.dataSpec?.source_type || 'Unknown'}</span></p>
                              <p>Epochs: <span className="text-foreground">{job.epochs}</span></p>
                            </div>
                          </div>
                          <div>
                            <h4 className="text-sm font-medium mb-2">Workers</h4>
                            <div className="text-xs space-y-1 text-muted-foreground">
                              {job.workerIds && job.workerIds.length > 0 ? (
                                job.workerIds.map(id => (
                                  <p key={id} className="font-mono">{id.substring(0, 8)}...</p>
                                ))
                              ) : (
                                <p>No workers assigned</p>
                              )}
                            </div>
                          </div>
                        </div>

                        {/* Mesh Topology Section */}
                        {job.mesh && (
                          <div className="mt-4 pt-4 border-t border-border">
                            <div className="flex items-center gap-2 mb-3">
                              <Network className="h-4 w-4 text-primary" />
                              <h4 className="text-sm font-medium">Mesh Topology</h4>
                              <span className={`text-xs px-2 py-0.5 rounded-full ${
                                job.mesh.status === 'active' ? 'bg-green-500/10 text-green-500' :
                                job.mesh.status === 'forming' ? 'bg-yellow-500/10 text-yellow-500' :
                                job.mesh.status === 'completed' ? 'bg-blue-500/10 text-blue-500' :
                                'bg-gray-500/10 text-gray-500'
                              }`}>
                                {job.mesh.status}
                              </span>
                            </div>
                            
                            <div className="grid grid-cols-4 gap-4 mb-4">
                              <div className="bg-card rounded-lg p-3 border border-border">
                                <div className="flex items-center gap-2 text-muted-foreground mb-1">
                                  <Grid3X3 className="h-3 w-3" />
                                  <span className="text-xs">TP × DP</span>
                                </div>
                                <p className="text-lg font-semibold">{job.mesh.tpGroupSize} × {job.mesh.dpGroupCount}</p>
                              </div>
                              <div className="bg-card rounded-lg p-3 border border-border">
                                <div className="flex items-center gap-2 text-muted-foreground mb-1">
                                  <Users className="h-3 w-3" />
                                  <span className="text-xs">Workers</span>
                                </div>
                                <p className="text-lg font-semibold">{job.mesh.totalWorkers}</p>
                              </div>
                              <div className="bg-card rounded-lg p-3 border border-border">
                                <div className="flex items-center gap-2 text-muted-foreground mb-1">
                                  <Activity className="h-3 w-3" />
                                  <span className="text-xs">Progress</span>
                                </div>
                                <p className="text-lg font-semibold">
                                  E{job.mesh.currentEpoch} / S{job.mesh.currentStep}
                                </p>
                              </div>
                              <div className="bg-card rounded-lg p-3 border border-border">
                                <div className="flex items-center gap-2 text-muted-foreground mb-1">
                                  <Cpu className="h-3 w-3" />
                                  <span className="text-xs">Session</span>
                                </div>
                                <p className="text-xs font-mono truncate">{job.mesh.sessionId?.substring(0, 12)}...</p>
                              </div>
                            </div>

                            {/* TP Groups Visualization */}
                            {job.mesh.topology?.tpGroups && job.mesh.topology.tpGroups.length > 0 && (
                              <div className="space-y-3">
                                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                                  <span>Tensor Parallel Groups</span>
                                  <span className="text-primary">→ Ring AllReduce for Data Parallel</span>
                                </div>
                                <div className="flex flex-wrap gap-3">
                                  {job.mesh.topology.tpGroups.map((group) => (
                                    <div 
                                      key={group.index} 
                                      className="bg-card rounded-lg p-3 border border-border min-w-[180px]"
                                    >
                                      <div className="flex items-center justify-between mb-2">
                                        <span className="text-xs font-medium text-primary">
                                          TP Group {group.index}
                                        </span>
                                        <span className="text-xs text-muted-foreground">
                                          Budget: {group.totalBudget.toFixed(1)}
                                        </span>
                                      </div>
                                      <div className="space-y-1">
                                        {group.workers.map((worker) => (
                                          <div 
                                            key={worker.workerId}
                                            className={`flex items-center gap-2 px-2 py-1 rounded text-xs ${
                                              worker.status === 'active' ? 'bg-green-500/10 border border-green-500/20' :
                                              worker.status === 'ready' ? 'bg-blue-500/10 border border-blue-500/20' :
                                              'bg-secondary border border-border'
                                            }`}
                                          >
                                            <div className={`w-1.5 h-1.5 rounded-full ${
                                              worker.status === 'active' ? 'bg-green-500 animate-pulse' :
                                              worker.status === 'ready' ? 'bg-blue-500' :
                                              'bg-gray-500'
                                            }`} />
                                            <span className="font-mono truncate flex-1">
                                              {worker.workerKey?.substring(0, 8) || worker.workerId.substring(0, 8)}
                                            </span>
                                            <span className="text-muted-foreground">
                                              R{worker.tpRank}
                                            </span>
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                  ))}
                                </div>
                                
                                {/* Ring Topology Legend */}
                                <div className="flex items-center gap-4 text-xs text-muted-foreground mt-2">
                                  <div className="flex items-center gap-1">
                                    <div className="w-2 h-2 rounded-full bg-green-500" />
                                    <span>Active</span>
                                  </div>
                                  <div className="flex items-center gap-1">
                                    <div className="w-2 h-2 rounded-full bg-blue-500" />
                                    <span>Ready</span>
                                  </div>
                                  <div className="flex items-center gap-1">
                                    <div className="w-2 h-2 rounded-full bg-gray-500" />
                                    <span>Assigned</span>
                                  </div>
                                  <span className="ml-4">R = TP Rank</span>
                                </div>
                              </div>
                            )}
                          </div>
                        )}

                        <div className="mt-4 pt-4 border-t border-border">
                          <h4 className="text-sm font-medium mb-2">Timeline</h4>
                          <div className="text-xs text-muted-foreground flex gap-8">
                            <p>Created: <span className="text-foreground">{new Date(job.createdAt).toLocaleString()}</span></p>
                            {job.startedAt && <p>Started: <span className="text-foreground">{new Date(job.startedAt).toLocaleString()}</span></p>}
                            {job.completedAt && <p>Completed: <span className="text-foreground">{new Date(job.completedAt).toLocaleString()}</span></p>}
                          </div>
                        </div>
                  </td>
                </tr>
                  )}
                </>
              );
            })}
              
              {jobs.length === 0 && !loading && (
                  <tr>
                <td colSpan={9} className="py-12 text-center">
                  <Activity className="h-12 w-12 mx-auto text-muted-foreground mb-3" />
                  <p className="text-muted-foreground">No jobs found</p>
                  <p className="text-xs text-muted-foreground mt-1">Start training to see jobs here</p>
                      </td>
                  </tr>
              )}
            </tbody>
          </table>
      </div>
    </div>
  );
}
