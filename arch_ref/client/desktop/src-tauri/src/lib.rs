//! Distensor Desktop Worker - Tauri Backend
//!
//! This module provides the Rust backend for the Distensor desktop worker app.
//! It handles daemon process management and IPC commands.

mod commands;
mod daemon;

use tauri_plugin_autostart::MacosLauncher;

/// Run the Tauri application.
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    env_logger::init();

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            Some(vec!["--flag", "minimized"]),
        ))
        .setup(|app| {
            // Start daemon on launch
            let handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                if let Err(e) = daemon::start_daemon(&handle).await {
                    log::error!("Failed to start daemon: {}", e);
                }
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_system_info,
            commands::start_daemon,
            commands::stop_daemon,
            commands::is_daemon_running,
            commands::get_daemon_port,
            commands::set_autostart,
            commands::get_autostart,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

