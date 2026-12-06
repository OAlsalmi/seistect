mod app;
mod sidebar;
mod viewport;
mod viewport_hud;

use app::SeisTectApp;

fn main() -> eframe::Result {
    env_logger::init();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SeisTect — High-Performance 3D Seismic Workstation (Rust + wgpu)")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "SeisTect",
        native_options,
        Box::new(|cc| Ok(Box::new(SeisTectApp::new(cc)))),
    )
}
