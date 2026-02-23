"use client";

import { useEffect, useState } from "react";
import { Activity, Server, Cpu, Zap, AlertCircle, Loader2, HardDrive, MemoryStick, Network, Grid3X3, Users } from "lucide-react";
import { StatsCard } from "@/components/dashboard/StatsCard";
import { api } from "@/lib/api";
import { useRouter } from "next/navigation";

// Types for network stats API
interface NetworkWorker {
  id: string;
  name: string | null;
  backendType: string;
  deviceName: string | null;
  memoryGb: number | null;
  status: string;
  reputationScore: number;
  tasksCompleted: number;
  region: string | null;
  lastHeartbeat: string | null;
}

interface CapacityByBackend {
  [key: string]: {
    count: number;
    activeCount: number;
    totalMemoryGb: number;
  };
}

interface TopologyWorker {
  workerId: string;
  workerKey?: string;
  workerName?: string;
  backendType: string;
  memoryGb?: number;
  tpRank: number;
  dpRank: number;
  status: string;
  computeBudget: number;
}

interface TPGroup {
  index: number;
  workers: TopologyWorker[];
  totalBudget: number;
}

interface MeshSession {
  sessionId: string;
  jobId: string;
  status: string;
  tpGroupSize: number;
  dpGroupCount: number;
  totalWorkers: number;
  currentEpoch: number;
  currentStep: number;
  totalSteps: number;
  startedAt?: string;
  modelArchitecture?: string;
  topology: {
    tpGroups: TPGroup[];
  };
}

interface NetworkStats {
  network: {
    totalWorkers: number;
    activeWorkers: number;
    busyWorkers: number;
    totalMemoryGb: number;
    activeMemoryGb: number;
    totalTasksCompleted: number;
    runningJobs: number;
    pendingTasks: number;
    activeMeshSessions?: number;
  };
  capacityByBackend: CapacityByBackend;
  meshSessions?: MeshSession[];
  workers: NetworkWorker[];
}

interface Job {
  id: string;
  status: string;
  estimatedCostUsd: string;
  createdAt: string;
}

export default function Home() {
  const [networkStats, setNetworkStats] = useState<NetworkStats | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const router = useRouter();

  useEffect(() => {
    let mounted = true;

    const fetchData = async () => {
      try {
        // Fetch network stats (public) and jobs (requires auth) in parallel
        const [networkResponse, jobsResponse] = await Promise.allSettled([
          api.get<NetworkStats>('/network/stats'),
          api.get<{ jobs: Job[] }>('/jobs?limit=5'),
        ]);

        if (!mounted) return;

        if (networkResponse.status === 'fulfilled') {
          setNetworkStats(networkResponse.value);
        }

        if (jobsResponse.status === 'fulfilled') {
          setJobs(jobsResponse.value.jobs);
        } else if (jobsResponse.status === 'rejected' && jobsResponse.reason.message?.includes('401')) {
          // Not logged in, redirect
           router.push('/login');
           return;
        }
      } catch (err: any) {
        console.error("Dashboard fetch error:", err);
        if (mounted) setError(err.message || "Failed to load dashboard data");
      } finally {
        if (mounted) setLoading(false);
      }
    };

    fetchData();
    const interval = setInterval(fetchData, 10000); // Refresh every 10s

    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, [router]);

  if (loading) {
      return (
        <div className="flex h-[50vh] items-center justify-center">
          <div className="flex flex-col items-center gap-4">
            <Loader2 className="h-8 w-8 animate-spin text-primary-500" />
            <p className="text-sm text-neutral-400 animate-pulse">Synchronizing with Mesh...</p>
          </div>
        </div>
      );
  }

  const network = networkStats?.network;
  const workers = networkStats?.workers || [];
  const capacityByBackend = networkStats?.capacityByBackend || {};
  const meshSessions = networkStats?.meshSessions || [];

  // Calculate running jobs from local jobs array as fallback
  const runningJobsCount = network?.runningJobs ?? jobs.filter(j => j.status === 'running' || j.status === 'pending').length;

  return (
    <div className="space-y-8 relative">
      {/* Background ambient glow */}
      <div className="fixed top-0 left-0 w-full h-full overflow-hidden -z-10 pointer-events-none">
        <div className="absolute top-[-20%] left-[-10%] w-[50%] h-[50%] bg-primary-500/5 rounded-full blur-[120px]" />
        <div className="absolute bottom-[-20%] right-[-10%] w-[50%] h-[50%] bg-secondary-500/5 rounded-full blur-[120px]" />
      </div>

      <div>
        <div className="flex items-center gap-3 mb-2">
          <h2 className="text-3xl font-bold tracking-tight text-white glow-text">Overview</h2>
          <span className="inline-flex items-center rounded-full bg-primary-500/10 px-3 py-1 text-xs font-medium text-primary-300 ring-1 ring-inset ring-primary-500/20 shadow-[0_0_10px_rgba(46,154,255,0.2)]">
            <span className="mr-1.5 h-1.5 w-1.5 rounded-full bg-primary-400 animate-pulse shadow-[0_0_5px_rgba(46,154,255,0.8)]"></span>
            Mainnet Live
          </span>
        </div>
        <p className="text-neutral-400">Global training network status and activity.</p>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg bg-red-500/10 p-4 text-red-400 border border-red-500/20">
          <AlertCircle className="h-4 w-4" />
          <p>{error}</p>
        </div>
      )}

      {/* Network Stats */}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <StatsCard
          title="Active Workers"
          value={network?.activeWorkers ?? 0}
          trend="neutral"
          icon={Server}
          variant="primary"
        />
        <StatsCard
          title="Total Workers"
          value={network?.totalWorkers ?? 0}
          trend="neutral"
          icon={Cpu}
          variant="default"
        />
        <StatsCard
          title="Running Jobs"
          value={runningJobsCount}
          trend="neutral"
          icon={Activity}
          variant="accent"
        />
        <StatsCard
          title="Network Memory"
          value={`${network?.activeMemoryGb ?? 0} GB`}
          trend="neutral"
          icon={MemoryStick}
          variant="secondary"
        />
      </div>

      {/* Capacity by Backend */}
      {Object.keys(capacityByBackend).length > 0 && (
        <div className="glass-panel rounded-xl p-6">
          <h3 className="font-bold text-white mb-4 flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-primary-400" />
            Compute Capacity
          </h3>
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            {Object.entries(capacityByBackend).map(([backend, stats]) => (
              <div key={backend} className="flex items-center gap-4 rounded-lg border border-white/5 bg-white/5 p-4 transition-all hover:bg-white/10 hover:border-primary-500/20 group">
                <div className={`flex h-10 w-10 items-center justify-center rounded-lg transition-colors ${
                  backend === 'cuda' ? 'bg-green-500/10 text-green-400 group-hover:bg-green-500/20' :
                  backend === 'mlx' ? 'bg-primary-500/10 text-primary-400 group-hover:bg-primary-500/20' :
                  backend === 'rocm' ? 'bg-red-500/10 text-red-400 group-hover:bg-red-500/20' :
                  'bg-neutral-500/10 text-neutral-400'
                }`}>
                  <Cpu className="h-5 w-5" />
                </div>
                <div>
                  <p className="text-sm font-bold uppercase tracking-wider text-white">{backend}</p>
                  <p className="text-xs text-neutral-400 font-mono mt-1">
                    <span className="text-white">{stats.activeCount}</span>/{stats.count} active • <span className="text-primary-300">{Math.round(stats.totalMemoryGb)} GB</span>
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Active Mesh Sessions */}
      {meshSessions.length > 0 && (
        <div className="glass-panel rounded-xl p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-bold text-white flex items-center gap-2">
              <Network className="w-4 h-4 text-primary-400" />
              Active Training Meshes
            </h3>
            <span className="text-xs font-mono text-primary-300 bg-primary-500/10 px-2 py-1 rounded border border-primary-500/20">
              {meshSessions.length} SESSION{meshSessions.length !== 1 ? 'S' : ''}
            </span>
          </div>
          
          <div className="space-y-6">
            {meshSessions.map((session) => (
              <div 
                key={session.sessionId} 
                className="rounded-xl border border-white/10 bg-white/5 p-5 hover:bg-white/10 transition-all"
              >
                {/* Session Header */}
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-3">
                    <div className={`flex h-10 w-10 items-center justify-center rounded-xl ${
                      session.status === 'active' 
                        ? 'bg-emerald-500/10 text-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.2)]' 
                        : 'bg-amber-500/10 text-amber-400 shadow-[0_0_10px_rgba(251,191,36,0.2)]'
                    }`}>
                      <Grid3X3 className="h-5 w-5" />
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <p className="font-bold text-white">
                          {session.modelArchitecture || 'Training Session'}
                        </p>
                        <span className={`text-[10px] font-bold uppercase px-2 py-0.5 rounded border ${
                          session.status === 'active' 
                            ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20' 
                            : 'bg-amber-500/10 text-amber-400 border-amber-500/20'
                        }`}>
                          {session.status}
                        </span>
                      </div>
                      <p className="text-xs text-neutral-500 font-mono">
                        Job: {session.jobId.slice(0, 8)}...
                      </p>
                    </div>
                  </div>
                  
                  {/* Mesh Config Badge */}
                  <div className="flex items-center gap-4">
                    <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-primary-500/10 border border-primary-500/20">
                      <span className="text-xs text-neutral-400">TP × DP</span>
                      <span className="font-bold text-primary-300 text-lg">
                        {session.tpGroupSize} × {session.dpGroupCount}
                      </span>
                    </div>
                    <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-white/5 border border-white/10">
                      <Users className="h-4 w-4 text-neutral-400" />
                      <span className="font-bold text-white">{session.totalWorkers}</span>
                      <span className="text-xs text-neutral-500">workers</span>
                    </div>
                  </div>
                </div>

                {/* Progress */}
                <div className="flex items-center gap-6 mb-4 text-sm">
                  <div className="flex items-center gap-2">
                    <span className="text-neutral-500">Epoch:</span>
                    <span className="font-mono text-white">{session.currentEpoch}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-neutral-500">Step:</span>
                    <span className="font-mono text-white">
                      {session.currentStep}
                      {session.totalSteps > 0 && <span className="text-neutral-500">/{session.totalSteps}</span>}
                    </span>
                  </div>
                  {session.totalSteps > 0 && (
                    <div className="flex-1 max-w-xs">
                      <div className="h-1.5 bg-white/10 rounded-full overflow-hidden">
                        <div 
                          className="h-full bg-gradient-to-r from-primary-500 to-primary-400 rounded-full transition-all duration-500"
                          style={{ width: `${Math.min(100, (session.currentStep / session.totalSteps) * 100)}%` }}
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* TP Groups Topology */}
                <div className="space-y-3">
                  <div className="flex items-center gap-2 text-xs text-neutral-500">
                    <span>Tensor Parallel Groups</span>
                    <span className="text-primary-400">→</span>
                    <span>Ring AllReduce for Data Parallel</span>
                  </div>
                  
                  <div className="flex flex-wrap gap-3">
                    {session.topology.tpGroups.map((group) => (
                      <div 
                        key={group.index}
                        className="flex-1 min-w-[200px] max-w-[280px] rounded-lg border border-white/10 bg-black/20 p-3"
                      >
                        <div className="flex items-center justify-between mb-2">
                          <span className="text-xs font-bold text-primary-400 uppercase tracking-wider">
                            TP Group {group.index}
                          </span>
                          <span className="text-[10px] text-neutral-500 font-mono">
                            Budget: {group.totalBudget.toFixed(1)}
                          </span>
                        </div>
                        <div className="space-y-1.5">
                          {group.workers.map((worker) => (
                            <div 
                              key={worker.workerId}
                              className={`flex items-center gap-2 px-2 py-1.5 rounded text-xs ${
                                worker.status === 'active' 
                                  ? 'bg-emerald-500/10 border border-emerald-500/20' 
                                  : worker.status === 'ready' 
                                  ? 'bg-primary-500/10 border border-primary-500/20' 
                                  : 'bg-white/5 border border-white/10'
                              }`}
                            >
                              <div className={`w-1.5 h-1.5 rounded-full ${
                                worker.status === 'active' ? 'bg-emerald-400 animate-pulse' :
                                worker.status === 'ready' ? 'bg-primary-400' :
                                'bg-neutral-500'
                              }`} />
                              <span className="font-mono text-white truncate flex-1">
                                {worker.workerName || worker.workerKey?.slice(0, 10) || worker.workerId.slice(0, 8)}
                              </span>
                              <span className="text-neutral-500 uppercase text-[10px]">
                                {worker.backendType}
                              </span>
                              <span className="text-primary-300 font-mono">
                                R{worker.tpRank}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Legend */}
                  <div className="flex items-center gap-6 text-[10px] text-neutral-500 mt-2 pt-2 border-t border-white/5">
                    <div className="flex items-center gap-1.5">
                      <div className="w-2 h-2 rounded-full bg-emerald-400" />
                      <span>Active</span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <div className="w-2 h-2 rounded-full bg-primary-400" />
                      <span>Ready</span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <div className="w-2 h-2 rounded-full bg-neutral-500" />
                      <span>Assigned</span>
                    </div>
                    <span className="text-neutral-600">•</span>
                    <span>R = TP Rank</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-7">
        {/* Workers Grid */}
        <div className="col-span-4 glass-panel rounded-xl p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-bold text-white">Network Workers</h3>
            <span className="text-xs font-mono text-primary-300 bg-primary-500/10 px-2 py-1 rounded border border-primary-500/20">
              {network?.activeWorkers ?? 0} ACTIVE / {network?.totalWorkers ?? 0} TOTAL
            </span>
          </div>
          
          {workers.length > 0 ? (
            <div className="grid gap-3 md:grid-cols-2">
              {workers.slice(0, 6).map((worker) => (
                <div 
                  key={worker.id} 
                  className="flex items-center gap-3 rounded-lg border border-white/5 bg-white/5 p-3 transition-all hover:bg-white/10 hover:border-primary-500/20"
                >
                  <div className={`flex h-8 w-8 items-center justify-center rounded-full ${
                    worker.status === 'online' ? 'bg-emerald-500/10 text-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.2)]' :
                    worker.status === 'busy' ? 'bg-primary-500/10 text-primary-400 shadow-[0_0_10px_rgba(0,240,255,0.2)]' :
                    'bg-neutral-500/10 text-neutral-500'
                  }`}>
                    <Server className="h-4 w-4" />
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-white truncate">
                      {worker.name || worker.deviceName || `Worker ${worker.id.slice(0, 8)}`}
                    </p>
                    <p className="text-xs text-neutral-500 font-mono">
                      {worker.backendType.toUpperCase()}
                      {worker.memoryGb ? ` • ${worker.memoryGb} GB` : ''}
                    </p>
                  </div>
                  <div className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider border ${
                    worker.status === 'online' ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20' :
                    worker.status === 'busy' ? 'bg-primary-500/10 text-primary-400 border-primary-500/20' :
                    'bg-neutral-500/10 text-neutral-400 border-neutral-500/20'
                  }`}>
                    {worker.status}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center h-[200px] rounded-lg border border-dashed border-white/10 bg-white/5 text-neutral-500">
              <Server className="h-8 w-8 mb-2 opacity-50" />
              <p className="text-sm">No workers registered</p>
              <p className="text-xs mt-1">Start a worker to see it here</p>
           </div>
          )}
          
          {workers.length > 6 && (
            <p className="text-xs text-primary-400 text-center mt-4 hover:text-primary-300 cursor-pointer">
              +{workers.length - 6} more workers
            </p>
          )}
        </div>
        
        {/* Recent Jobs */}
        <div className="col-span-3 glass-panel rounded-xl p-6">
          <h3 className="font-bold text-white mb-4">Recent Jobs</h3>
           <div className="space-y-2">
            {jobs.map((job) => (
               <div key={job.id} className="flex items-center justify-between border-b border-white/5 pb-3 last:border-0 last:pb-0 hover:bg-white/5 p-2 rounded-lg transition-colors">
                 <div className="flex items-center gap-3">
                   <div className={`flex h-8 w-8 items-center justify-center rounded-full ${
                     job.status === 'running' ? 'bg-primary-500/10 text-primary-400 shadow-[0_0_10px_rgba(0,240,255,0.2)]' :
                     job.status === 'completed' ? 'bg-emerald-500/10 text-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.2)]' :
                     job.status === 'failed' ? 'bg-red-500/10 text-red-400 shadow-[0_0_10px_rgba(239,68,68,0.2)]' :
                     'bg-neutral-500/10 text-neutral-500'
                   }`}>
                      <Activity className="h-4 w-4" />
                   </div>
                   <div className="space-y-0.5">
                     <p className="text-sm font-mono text-white leading-none truncate max-w-[100px]" title={job.id}>
                      {job.id.slice(0, 8)}...
                     </p>
                     <p className="text-[10px] text-neutral-500 uppercase tracking-wider font-bold">
                        {job.status}
                     </p>
                   </div>
                 </div>
                 <div className="text-right">
                    <div className="font-mono text-sm text-white">
                        ${parseFloat(job.estimatedCostUsd || "0").toFixed(2)}
                    </div>
                    <div className="text-[10px] text-neutral-500">
                        {new Date(job.createdAt).toLocaleDateString()}
                    </div>
                 </div>
               </div>
             ))}
             
            {jobs.length === 0 && (
                 <div className="text-center py-12 text-neutral-500 text-sm border border-dashed border-white/10 rounded-lg">
                   No jobs found
                 </div>
             )}
           </div>
        </div>
      </div>
    </div>
  );
}
