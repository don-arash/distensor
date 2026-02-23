//! Python daemon process management.
//!
//! This module handles spawning, monitoring, and stopping the Python worker daemon.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::AppHandle;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::time::{sleep, Duration};

/// Default port for the daemon IPC server.
pub const DAEMON_PORT: u16 = 19283;

/// Default coordinator URL for development.
#[cfg(debug_assertions)]
pub const COORDINATOR_URL: &str = "http://localhost:3001";

/// Production coordinator URL.
#[cfg(not(debug_assertions))]
pub const COORDINATOR_URL: &str = "https://api.distensor.io";

/// Global daemon process handle.
static DAEMON_PROCESS: once_cell::sync::Lazy<Arc<Mutex<Option<Child>>>> =
    once_cell::sync::Lazy::new(|| Arc::new(Mutex::new(None)));

/// Flag indicating if the daemon is running.
static DAEMON_RUNNING: AtomicBool = AtomicBool::new(false);

/// Daemon launch mode - either a binary path or Python module.
enum DaemonLaunchMode {
    Binary(PathBuf),
    PythonModule { python_dir: PathBuf },
}

/// Get how to launch the daemon.
fn get_daemon_launch_mode(_app: &AppHandle) -> Result<DaemonLaunchMode, String> {
    // In development, look in the Python dist directory first, then fall back to Python module
    #[cfg(debug_assertions)]
    {
        let project_root = std::env::current_dir()
            .map_err(|e| e.to_string())?
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .map(|p| p.to_path_buf())
            .ok_or("Could not find project root")?;

        // Try binary first
        let binary_path = project_root.join("python/dist/darwin-arm64/distensor-daemon");
        if binary_path.exists() {
            return Ok(DaemonLaunchMode::Binary(binary_path));
        }

        // Fall back to Python module
        let python_dir = project_root.join("python");
        if python_dir.exists() {
            return Ok(DaemonLaunchMode::PythonModule { python_dir });
        }

        return Err("Could not find daemon binary or Python module".to_string());
    }

    // In production, use the bundled resource
    #[cfg(not(debug_assertions))]
    {
        let resource_path = _app
            .path()
            .resource_dir()
            .map_err(|e| e.to_string())?
            .join("distensor-daemon");

        if resource_path.exists() {
            Ok(DaemonLaunchMode::Binary(resource_path))
        } else {
            Err(format!("Daemon binary not found at {:?}", resource_path))
        }
    }
}

/// Start the Python daemon process.
pub async fn start_daemon(app: &AppHandle) -> Result<(), String> {
    let mut process = DAEMON_PROCESS.lock().await;

    // Check if already running
    if process.is_some() {
        log::info!("Daemon already running");
        return Ok(());
    }

    let launch_mode = get_daemon_launch_mode(app)?;

    let child = match launch_mode {
        DaemonLaunchMode::Binary(path) => {
            log::info!("Starting daemon from binary: {:?}", path);
            Command::new(&path)
                .arg("--port")
                .arg(DAEMON_PORT.to_string())
                .arg("--coordinator-url")
                .arg(COORDINATOR_URL)
                .arg("--log-level")
                .arg("INFO")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .map_err(|e| format!("Failed to spawn daemon binary: {}", e))?
        }
        DaemonLaunchMode::PythonModule { python_dir } => {
            log::info!("Starting daemon via Python module in {:?}", python_dir);
            // Use uv to run the Python module
            Command::new("uv")
                .current_dir(&python_dir)
                .arg("run")
                .arg("python")
                .arg("-m")
                .arg("distensor.worker.daemon")
                .arg("--port")
                .arg(DAEMON_PORT.to_string())
                .arg("--coordinator-url")
                .arg(COORDINATOR_URL)
                .arg("--log-level")
                .arg("INFO")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .map_err(|e| format!("Failed to spawn daemon via uv: {}", e))?
        }
    };

    *process = Some(child);
    DAEMON_RUNNING.store(true, Ordering::SeqCst);

    // Wait for daemon to be ready
    let client = reqwest::Client::new();
    let health_url = format!("http://127.0.0.1:{}/health", DAEMON_PORT);

    for _ in 0..50 {
        sleep(Duration::from_millis(200)).await;

        match client.get(&health_url).send().await {
            Ok(resp) if resp.status().is_success() => {
                log::info!("Daemon is ready");
                return Ok(());
            }
            _ => continue,
        }
    }

    Err("Daemon failed to start within timeout".to_string())
}

/// Stop the Python daemon process.
pub async fn stop_daemon() -> Result<(), String> {
    let mut process = DAEMON_PROCESS.lock().await;

    if let Some(mut child) = process.take() {
        log::info!("Stopping daemon");

        // Try graceful shutdown first
        let client = reqwest::Client::new();
        let _ = client
            .post(format!("http://127.0.0.1:{}/stop", DAEMON_PORT))
            .send()
            .await;

        // Give it a moment to shut down gracefully
        sleep(Duration::from_millis(500)).await;

        // Force kill if still running
        let _ = child.kill().await;
        let _ = child.wait().await;

        DAEMON_RUNNING.store(false, Ordering::SeqCst);
        log::info!("Daemon stopped");
    }

    Ok(())
}

/// Check if the daemon is currently running.
pub fn is_running() -> bool {
    DAEMON_RUNNING.load(Ordering::SeqCst)
}

/// Get the daemon port.
pub fn get_port() -> u16 {
    DAEMON_PORT
}

