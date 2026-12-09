use egui::{Button, ComboBox, Grid, Slider, Ui};

use crate::{asset::Asset, controller::icons};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResectionAction {
    Undo,
    Reset,
}

#[derive(Debug, Default)]
pub struct ResectionWidget {
    enabled: bool,
    volume: usize,
    radius: u32,
    pending_action: Option<ResectionAction>,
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

    pub fn volume(&self) -> usize {
        self.volume
    }

    pub fn take_action(&mut self) -> Option<ResectionAction> {
        self.pending_action.take()
    }

    pub fn show(&mut self, ui: &mut Ui, asset: &Asset) {
        let volumes = &asset.volumes;
        if volumes.is_empty() {
            self.enabled = false;
            ui.vertical_centered(|ui| {
                ui.weak("Open .nii.gz files using the [📂 open] button");
            });
            return;
        }

        if self.volume >= volumes.len() {
            self.volume = volumes.len() - 1;
        }

        let volume_id = volumes[self.volume].settings().id;
        let has_history = asset.has_resection_history(volume_id);

        Grid::new("ResectionWidgetGrid")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Tool").on_hover_text(
                    "Enable the resection tool to click on the selected volume \
                     and add the hit region to a resection mask.",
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
                    .on_hover_text("Brush radius in voxels (1 voxel = 1 mm on BraTS).");
                ui.add(Slider::new(&mut self.radius, 1..=20).suffix(" vox"));
                ui.end_row();

                ui.label("Volume")
                    .on_hover_text("Volume on which resection takes place.");
                ComboBox::from_id_salt("ResectionVolume")
                    .selected_text(volumes[self.volume].settings().name.clone())
                    .width(ui.available_width())
                    .show_ui(ui, |ui| {
                        for (index, volume) in volumes.iter().enumerate() {
                            ui.selectable_value(
                                &mut self.volume,
                                index,
                                volume.settings().name.clone(),
                            );
                        }
                    });
                ui.end_row();

                ui.label("History")
                    .on_hover_text("Undo the last resection step or reset the resection mask.");
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            has_history,
                            Button::new(format!(
                                "{} Undo",
                                icons::regular::ARROW_COUNTER_CLOCKWISE
                            )),
                        )
                        .on_hover_text("Undo the last resection step on the selected volume.")
                        .clicked()
                    {
                        self.pending_action = Some(ResectionAction::Undo);
                    }

                    if ui
                        .add_enabled(
                            has_history,
                            Button::new(format!("{} Reset", icons::regular::TRASH)),
                        )
                        .on_hover_text(
                            "Clear the entire resection mask for the selected volume.",
                        )
                        .clicked()
                    {
                        self.pending_action = Some(ResectionAction::Reset);
                    }
                });
                ui.end_row();
            });
    }
}
