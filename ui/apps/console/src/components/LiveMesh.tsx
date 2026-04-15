import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { RunResponse, WorkerResponse } from "@distensor/api-client";

export interface MeshSelection {
  kind: "run" | "worker";
  id: string;
}

interface LiveMeshProps {
  workers: WorkerResponse[];
  runs: RunResponse[];
  myWorkerIds: Set<string>;
  myRunIds: Set<string>;
  selection: MeshSelection | null;
  selectedRunWorkerIds: Set<string>;
  onSelect: (s: MeshSelection | null) => void;
  tick: number; // incremented when a run emits a step (triggers flow pulses)
}

/**
 * Deterministic hash → [0, 1), used to position workers on a stable sphere.
 */
function hash(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 100000) / 100000;
}

/** Fibonacci-ish sphere placement derived from a hash. */
function positionFor(nodeId: string): THREE.Vector3 {
  const a = hash(nodeId);
  const b = hash(nodeId + "x");
  const theta = a * Math.PI * 2;
  const phi = Math.acos(2 * b - 1);
  const r = 2.2;
  return new THREE.Vector3(
    r * Math.sin(phi) * Math.cos(theta),
    r * Math.cos(phi),
    r * Math.sin(phi) * Math.sin(theta),
  );
}

type NodeObj = {
  worker: WorkerResponse;
  pos: THREE.Vector3;
  mesh: THREE.Mesh;
  halo: THREE.Mesh;
};

export default function LiveMesh(props: LiveMeshProps) {
  const {
    workers,
    myWorkerIds,
    selection,
    selectedRunWorkerIds,
    onSelect,
    tick,
  } = props;

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  // Refs so the render loop can read the latest state without re-instantiating.
  const stateRef = useRef({
    workers,
    myWorkerIds,
    selection,
    selectedRunWorkerIds,
    tick,
    lastTick: tick,
    pulses: [] as { t0: number; dur: number }[],
  });
  useEffect(() => {
    if (stateRef.current.tick !== tick) {
      stateRef.current.pulses.push({ t0: performance.now(), dur: 1200 });
      if (stateRef.current.pulses.length > 12) stateRef.current.pulses.shift();
    }
    stateRef.current.workers = workers;
    stateRef.current.myWorkerIds = myWorkerIds;
    stateRef.current.selection = selection;
    stateRef.current.selectedRunWorkerIds = selectedRunWorkerIds;
    stateRef.current.tick = tick;
  }, [workers, myWorkerIds, selection, selectedRunWorkerIds, tick]);

  // Stable positions keyed by node_id.
  const positions = useMemo(() => {
    const m = new Map<string, THREE.Vector3>();
    workers.forEach((w) => m.set(w.node_id, positionFor(w.node_id)));
    return m;
  }, [workers]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      50,
      wrap.clientWidth / wrap.clientHeight,
      0.1,
      100,
    );
    camera.position.set(0, 0.4, 6);

    const renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0);

    // Central hub.
    const hub = new THREE.Mesh(
      new THREE.SphereGeometry(0.14, 20, 20),
      new THREE.MeshBasicMaterial({ color: new THREE.Color("#7af2dc") }),
    );
    scene.add(hub);

    // Dust field.
    const dustCount = 240;
    const dustGeom = new THREE.BufferGeometry();
    const dustPos = new Float32Array(dustCount * 3);
    for (let i = 0; i < dustCount; i++) {
      dustPos[i * 3] = (Math.random() - 0.5) * 10;
      dustPos[i * 3 + 1] = (Math.random() - 0.5) * 6;
      dustPos[i * 3 + 2] = (Math.random() - 0.5) * 6;
    }
    dustGeom.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
    const dust = new THREE.Points(
      dustGeom,
      new THREE.PointsMaterial({
        color: new THREE.Color("#36b5a0"),
        size: 0.02,
        transparent: true,
        opacity: 0.3,
      }),
    );
    scene.add(dust);

    const nodeGeom = new THREE.SphereGeometry(0.1, 18, 18);
    const haloGeom = new THREE.SphereGeometry(0.22, 18, 18);
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    const nodes: NodeObj[] = [];
    const nodesByMesh = new Map<THREE.Mesh, WorkerResponse>();

    function rebuildNodes() {
      nodes.forEach((n) => {
        scene.remove(n.mesh);
        scene.remove(n.halo);
        (n.mesh.material as THREE.Material).dispose();
        (n.halo.material as THREE.Material).dispose();
      });
      nodes.length = 0;
      nodesByMesh.clear();

      stateRef.current.workers.forEach((w) => {
        const pos = positions.get(w.node_id) ?? positionFor(w.node_id);
        const mat = new THREE.MeshBasicMaterial({
          color: new THREE.Color("#36b5a0"),
          transparent: true,
          opacity: 0.9,
        });
        const mesh = new THREE.Mesh(nodeGeom, mat);
        mesh.position.copy(pos);
        scene.add(mesh);
        const halo = new THREE.Mesh(
          haloGeom,
          new THREE.MeshBasicMaterial({
            color: new THREE.Color("#fbbf24"),
            transparent: true,
            opacity: 0,
          }),
        );
        halo.position.copy(pos);
        scene.add(halo);
        nodes.push({ worker: w, pos, mesh, halo });
        nodesByMesh.set(mesh, w);
      });
    }
    rebuildNodes();

    // When the worker set changes, re-mount via the effect key below.

    // Edges — drawn dynamically when a run is selected. We reuse a fixed-size
    // pool of Line objects to avoid churn.
    const MAX_EDGES = 200;
    const edgePool: THREE.Line[] = [];
    for (let i = 0; i < MAX_EDGES; i++) {
      const g = new THREE.BufferGeometry();
      g.setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array(6), 3),
      );
      const line = new THREE.Line(
        g,
        new THREE.LineBasicMaterial({
          color: new THREE.Color("#5ce0c8"),
          transparent: true,
          opacity: 0,
        }),
      );
      line.visible = false;
      scene.add(line);
      edgePool.push(line);
    }

    const wrapEl = wrap;
    const canvasEl = canvas;
    function onResize() {
      const w = wrapEl.clientWidth;
      const h = wrapEl.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    }
    onResize();
    const ro = new ResizeObserver(onResize);
    ro.observe(wrapEl);

    // Click → select worker. If the click hits empty space, clear selection.
    function onPointerDown(ev: PointerEvent) {
      const rect = canvasEl.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const meshes = nodes.map((n) => n.mesh);
      const hits = raycaster.intersectObjects(meshes, false);
      if (hits.length > 0) {
        const worker = nodesByMesh.get(hits[0].object as THREE.Mesh);
        if (worker) onSelect({ kind: "worker", id: worker.node_id });
      } else {
        onSelect(null);
      }
    }
    canvas.addEventListener("pointerdown", onPointerDown);

    let raf = 0;
    const start = performance.now();
    function frame(now: number) {
      const t = (now - start) / 1000;
      const st = stateRef.current;

      // Update node state.
      const selectedIds = st.selectedRunWorkerIds;
      const selectedWorkerId =
        st.selection?.kind === "worker" ? st.selection.id : null;
      const runSelected = st.selection?.kind === "run";

      nodes.forEach((n) => {
        const w = n.worker;
        const isMine = st.myWorkerIds.has(w.node_id);
        const isInSelectedRun = selectedIds.has(w.node_id);
        const isSelected = selectedWorkerId === w.node_id;

        const mat = n.mesh.material as THREE.MeshBasicMaterial;
        // Base color by status.
        let color = "#36b5a0"; // idle
        if (w.status === "busy") color = "#5ce0c8";
        if (!w.is_alive) color = "#555c66";
        if (isSelected) color = "#7af2dc";
        mat.color.set(color);

        // Opacity: dim workers not in selected run.
        let baseOpacity = 0.75;
        if (w.status === "busy") baseOpacity = 1.0;
        if (!w.is_alive) baseOpacity = 0.35;
        if (runSelected && !isInSelectedRun) baseOpacity *= 0.22;
        mat.opacity = baseOpacity;

        // Halo: amber for "yours", brighter when selected or in selected run.
        const haloMat = n.halo.material as THREE.MeshBasicMaterial;
        let haloOpacity = 0;
        if (isMine) haloOpacity = 0.28;
        if (isInSelectedRun) haloOpacity = 0.45;
        if (isSelected) haloOpacity = 0.6;
        haloMat.opacity = haloOpacity;

        // Pulse scale for busy or selected workers.
        const busyPulse = w.status === "busy" ? 1 + Math.sin(t * 3 + hash(w.node_id) * 10) * 0.08 : 1;
        n.mesh.scale.setScalar(busyPulse);
      });

      // Edges — only drawn when a run is selected. Connect each selected worker
      // to the next one in the list to form a ring-ish topology.
      edgePool.forEach((line) => {
        line.visible = false;
      });
      if (runSelected && selectedIds.size > 1) {
        const selectedNodes = nodes.filter((n) => selectedIds.has(n.worker.node_id));
        const count = Math.min(selectedNodes.length, MAX_EDGES);
        for (let i = 0; i < count; i++) {
          const a = selectedNodes[i].pos;
          const b = selectedNodes[(i + 1) % count].pos;
          const line = edgePool[i];
          const positions = line.geometry.attributes.position as THREE.BufferAttribute;
          positions.setXYZ(0, a.x, a.y, a.z);
          positions.setXYZ(1, b.x, b.y, b.z);
          positions.needsUpdate = true;
          const mat = line.material as THREE.LineBasicMaterial;
          // Pulse opacity if any pulse is live.
          let pulseFactor = 0;
          for (const p of st.pulses) {
            const age = now - p.t0;
            if (age >= 0 && age <= p.dur) {
              const phase = age / p.dur;
              pulseFactor = Math.max(pulseFactor, 1 - Math.abs(phase - 0.5) * 2);
            }
          }
          mat.opacity = 0.45 + 0.45 * pulseFactor;
          line.visible = true;
        }
        // Prune finished pulses.
        st.pulses = st.pulses.filter((p) => now - p.t0 < p.dur);
      }

      // Hub — gentle pulse.
      hub.scale.setScalar(1 + Math.sin(t * 1.4) * 0.08);

      // Scene rotation — slow auto-orbit unless something is selected.
      if (!st.selection) {
        scene.rotation.y = t * 0.06;
      } else {
        scene.rotation.y += (0 - scene.rotation.y) * 0.05;
      }

      dust.rotation.y = t * 0.02;

      renderer.render(scene, camera);
      raf = requestAnimationFrame(frame);
    }
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("pointerdown", onPointerDown);
      nodes.forEach((n) => {
        (n.mesh.material as THREE.Material).dispose();
        (n.halo.material as THREE.Material).dispose();
      });
      nodeGeom.dispose();
      haloGeom.dispose();
      edgePool.forEach((l) => {
        l.geometry.dispose();
        (l.material as THREE.Material).dispose();
      });
      hub.geometry.dispose();
      (hub.material as THREE.Material).dispose();
      dustGeom.dispose();
      (dust.material as THREE.Material).dispose();
      renderer.dispose();
    };
    // Re-mount when the set of workers changes (new/removed node_ids).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [positions.size, onSelect]);

  return (
    <div ref={wrapRef} className="live-mesh">
      <canvas ref={canvasRef} className="live-mesh-canvas" />
      <div className="live-mesh-legend">
        <span><span className="dot dot-busy" /> busy</span>
        <span><span className="dot dot-idle" /> idle</span>
        <span><span className="dot dot-offline" /> offline</span>
        <span><span className="dot dot-mine" /> yours</span>
      </div>
    </div>
  );
}
