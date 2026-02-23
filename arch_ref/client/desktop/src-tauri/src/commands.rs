//! Tauri IPC command handlers.
//!
//! These commands are exposed to the frontend via Tauri's invoke system.

use serde::Serialize;
use tauri::AppHandle;
use tauri_plugin_autostart::ManagerExt;

use crate::daemon;

/// System information returned to the frontend.
#[derive(Debug, Serialize)]
pub struct SystemInfo {
    pub os: String,
    pub arch: String,
    pub version: String,
}

/// Get system information.
#[tauri::command]
pub fn get_system_info() -> SystemInfo {
    SystemInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
    }
}

/// Start the Python daemon process.
#[tauri::command]
pub async fn start_daemon(app: AppHandle) -> Result<(), String> {
    daemon::start_daemon(&app).await
}

/// Stop the Python daemon process.
#[tauri::command]
pub async fn stop_daemon() -> Result<(), String> {
    daemon::stop_daemon().await
}

/// Check if the daemon is currently running.
#[tauri::command]
pub fn is_daemon_running() -> bool {
    daemon::is_running()
}

/// Get the daemon port.
#[tauri::command]
pub fn get_daemon_port() -> u16 {
    daemon::get_port()
}

/// Set autostart preference.
#[tauri::command]
pub fn set_autostart(app: AppHandle, enabled: bool) -> Result<(), String> {
    let autostart = app.autolaunch();

    if enabled {
        autostart.enable().map_err(|e| e.to_string())
    } else {
        autostart.disable().map_err(|e| e.to_string())
    }
}

/// Get autostart status.
#[tauri::command]
pub fn get_autostart(app: AppHandle) -> Result<bool, String> {
    app.autolaunch().is_enabled().map_err(|e| e.to_string())
}

