use egui::{Button, Checkbox, Color32, ComboBox, Grid, Slider, Ui};

use crate::{asset::Asset, controller::icons, metrics::ResectionMetrics};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResectionAction {
    Undo,
    Reset,
}

#[derive(Debug, Default)]
pub struct ResectionWidget {
    enabled: bool,
    /// Index into `asset.volumes` of the click layer (the first ticked volume).
    volume: usize,
    radius: u32,
    pending_action: Option<ResectionAction>,
    metrics: ResectionMetrics,
    binary_mode: bool,
    /// Ids of the ticked volumes, in the order they were ticked.
    /// The first one is the click layer; the others are cut at the same spot.
    selected: Vec<u64>,
    /// Volumes the widget has already seen, so newly loaded ones get ticked once.
    seen: Vec<u64>,
}

impl ResectionWidget {
    pub fn new() -> Self {
        Self {
            radius: 5,
            ..Default::default()
        }
    }

    pub fn radius(&self) -> u32 {
        self.radius
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Index of the click layer: the volume the click ray is traced through.
    pub fn volume(&self) -> usize {
        self.volume
    }

    /// Ids of the other ticked volumes, cut at the same spot as the click layer.
    pub fn linked_volumes(&self) -> &[u64] {
        self.selected.get(1..).unwrap_or(&[])
    }

    /// Ids of all ticked volumes.
    pub fn selected_volumes(&self) -> &[u64] {
        &self.selected
    }

    pub fn take_action(&mut self) -> Option<ResectionAction> {
        self.pending_action.take()
    }

    pub fn binary_mode(&self) -> bool {
        self.binary_mode
    }

    pub fn set_metrics(&mut self, metrics: ResectionMetrics) {
        self.metrics = metrics;
    }

    pub fn show(&mut self, ui: &mut Ui, asset: &Asset) {
        let volumes = &asset.volumes;

        if volumes.is_empty() {
            self.enabled = false;
            self.selected.clear();
            ui.vertical_centered(|ui| {
                ui.weak("Open .nii.gz files using the [📂 open] button");
            });
            return;
        }

        // Forget volumes that have been removed.
        self.selected
            .retain(|id| volumes.iter().any(|v| v.settings().id == *id));

        // Tick newly loaded volumes by default (in loading order).
        for volume in volumes.iter() {
            let id = volume.settings().id;
            if !self.seen.contains(&id) {
                self.seen.push(id);
                self.selected.push(id);
            }
        }
        // Always keep at least one volume ticked.
        if self.selected.is_empty() {
            self.selected.push(volumes[0].settings().id);
        }

        // The first ticked volume is the click layer.
        let click_id = self.selected[0];
        self.volume = volumes
            .iter()
            .position(|v| v.settings().id == click_id)
            .unwrap_or(0);
        let has_history = self
            .selected
            .iter()
            .any(|&id| asset.has_resection_history(id));

        let name_of = |id: u64| {
            volumes
                .iter()
                .find(|v| v.settings().id == id)
                .map(|v| v.settings().name.clone())
                .unwrap_or_default()
        };
        let summary = self
            .selected
            .iter()
            .map(|&id| name_of(id))
            .collect::<Vec<_>>()
            .join(", ");

        Grid::new("ResectionWidgetGrid")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Tool").on_hover_text(
                    "Enable the resection tool to click on the selected volumes \
                     and add the hit region to their resection masks.",
                );
                ui.toggle_value(
                    &mut self.enabled,
                    format!("{} Resect", icons::regular::ERASER),
                )
                .on_hover_text(
                    "Toggle resection mode. While active, left-clicking on the \
                     volume resects around the hit voxel instead of rotating the camera.",
                );
                ui.end_row();

                ui.label("Radius")
                    .on_hover_text("Brush radius in voxels (1 voxel = 1 mm on our scans).");
                ui.add(Slider::new(&mut self.radius, 1..=20).suffix(" vox"));
                ui.end_row();

                ui.label("Volumes")
                    .on_hover_text("Volumes where the resection takes place.");
                ComboBox::from_id_salt("ResectionVolumes")
                    .selected_text(summary)
                    .width(ui.available_width())
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show_ui(ui, |ui| {
                        for volume in volumes.iter() {
                            let id = volume.settings().id;
                            let mut checked = self.selected.contains(&id);
                            let label = volume.settings().name.clone();
                            let can_change = !(checked && self.selected.len() == 1);
                            let response =
                                ui.add_enabled(can_change, Checkbox::new(&mut checked, label));
                            if response.changed() {
                                if checked {
                                    self.selected.push(id);
                                } else {
                                    self.selected.retain(|&s| s != id);
                                }
                            }
                        }
                    });
                ui.end_row();

                ui.label("History")
                    .on_hover_text("Undo the last resection step or reset the resection masks.");
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            has_history,
                            Button::new(format!(
                                "{} Undo",
                                icons::regular::ARROW_COUNTER_CLOCKWISE
                            )),
                        )
                        .on_hover_text("Undo the last resection step on the selected volumes.")
                        .clicked()
                    {
                        self.pending_action = Some(ResectionAction::Undo);
                    }

                    if ui
                        .add_enabled(
                            has_history,
                            Button::new(format!("{} Reset", icons::regular::TRASH)),
                        )
                        .on_hover_text("Clear the resection masks of the selected volumes.")
                        .clicked()
                    {
                        self.pending_action = Some(ResectionAction::Reset);
                    }
                });
                ui.end_row();
            });

        ui.separator();
        ui.heading("Resection Metrics");

        if self.metrics.near_tumor_warning {
            let dist_str = self
                .metrics
                .min_sdf_mm
                .map(|d| format!("{d:.2} mm"))
                .unwrap_or_else(|| "<= 5.00 mm".to_string());
            ui.colored_label(
                Color32::from_rgb(235, 87, 87),
                format!("⚠ Within 5 mm of tumor boundary (min: {dist_str})"),
            );
        }

        Grid::new("ResectionMetricsGrid")
            .num_columns(2)
            .striped(true)
            .show(ui, |ui| {
                ui.label("Brain removed:");
                ui.label(format!(
                    "{:.2} cm³ ({:.2}%)",
                    self.metrics.brain_removed_cm3, self.metrics.brain_removed_pct
                ));
                ui.end_row();

                ui.label("Tumor removed:");
                ui.label(format!("{:.2}%", self.metrics.tumor_removed_pct));
                ui.end_row();

                ui.label("Tumor left:");
                ui.label(format!(
                    "{:.2} / {:.2} cm³",
                    self.metrics.tumor_left_cm3, self.metrics.total_tumor_cm3
                ));
                ui.end_row();

                ui.label("Healthy brain removed:");
                ui.label(format!("{:.2} cm³", self.metrics.healthy_removed_cm3));
                ui.end_row();
            });

        ui.add_space(6.0);
        ui.checkbox(&mut self.binary_mode, "Binary threshold (>= 128)");
    }
}
