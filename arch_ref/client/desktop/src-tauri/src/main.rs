//! Distensor Desktop Worker - Main Entry Point

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    distensor_desktop_lib::run()
}

