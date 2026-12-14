pub mod colormap;
pub mod crop;
pub mod environment;
pub mod hdri;
pub mod line;
pub mod material;
pub mod noise;
pub mod radiance;
pub mod texture;
pub mod tractography;
pub mod volume;
pub mod volume_fraction;
pub mod volume_mask;

use std::{collections::HashMap, f32::consts::PI};

use environment::Environment;
use glam::{IVec3, Mat4, UVec3};
use line::LineBuffer;
use tractography::Tractography;
use volume::{PhysicalVolume, SLOTS};

use crate::{
    asset::{
        colormap::Colormap, crop::CropBuffer, hdri::HdriBuffer, radiance::GaussianRadianceBuffer,
        volume_fraction::VolumeFractionBuffer, volume_mask::VolumeMaskBuffer,
    },
    controller::{settings::RenderMode, widgets::resection::ResectionAction, Controller},
    file::FileStage,
    gpu::Gpu,
};

pub struct Asset {
    pub colormap: Colormap,
    pub environment: Environment,
    pub tractography: Tractography,
    pub hdri: HdriBuffer,
    pub crop: CropBuffer,

    pub line: Option<LineBuffer>,
    pub volumes: Vec<VolumeFractionBuffer>,
    pub masks: Vec<VolumeMaskBuffer>,
    // The single shared medium: transfer-function tables + baked extinction
    // for the cascades, plus a `line_extinction` side texture the line deposit
    // fills. Allocated whenever a volume OR a line is loaded.
    pub physical_volume: Option<PhysicalVolume>,
    // Primary cascade. Combined: occlusion = volume + lines, sampled by both
    // renderers. Overlay: occlusion = volume only, sampled by the volume renderer.
    pub radiance: Option<GaussianRadianceBuffer>,
    // Overlay only, and only when a volume is also present: the line-only cascade
    // the line surface shader samples so lines self-shadow without volume shadows.
    pub radiance_lines: Option<GaussianRadianceBuffer>,

    // Last `settings.volume` / `settings.index_buffer_size` baked into
    // `line`'s acceleration structure; a mismatch triggers `LineBuffer::resize`.
    volume: u32,
    index_buffer_size: u32,

    // (size, world→texture transform, radiance divisor, has_volume, has_line) the
    // `physical_volume` + `radiance` were last built for. Mode-independent so a
    // mode toggle doesn't churn them.
    physical_key: Option<(UVec3, Mat4, u32, bool, bool)>,
    // (has_volume, has_line, render_mode, lobes): drives `radiance_lines`
    // (de)allocation and the `set_cascade_opts` calls.
    cascade_key: Option<(bool, bool, RenderMode, u32)>,

    pub changed: bool,
    pending_change: bool,
    /// Per-volume stack of `(center, radius)` resection spheres for undo/reset.
    resection_history: HashMap<u64, Vec<(UVec3, u32)>>,
}

impl Asset {
    pub fn new(gpu: &Gpu) -> Self {
        Self {
            colormap: Colormap::new(gpu),
            environment: Environment::new(gpu),
            tractography: Tractography::new(gpu),
            crop: CropBuffer::new(gpu),
            hdri: HdriBuffer::new(gpu),
            masks: vec![VolumeMaskBuffer::none(gpu)],

            line: None,
            volumes: Vec::new(),
            physical_volume: None,
            radiance: None,
            radiance_lines: None,
            volume: 0,
            index_buffer_size: 0,
            physical_key: None,
            cascade_key: None,
            changed: false,
            pending_change: false,
            resection_history: HashMap::new(),
        }
    }

    pub fn update(&mut self, gpu: &Gpu, controller: &mut Controller) {
        self.changed = std::mem::take(&mut self.pending_change);

        if let Some(action) = controller.take_resection_action() {
            if let Some(volume) = self.volumes.get(controller.resection().volume()) {
                let active_id = volume.settings().id;
                let mut ids = vec![active_id];
                ids.extend(
                    controller
                        .resection()
                        .linked_volumes()
                        .iter()
                        .copied()
                        .filter(|&id| id != active_id),
                );

                for id in ids {
                    match action {
                        ResectionAction::Undo => self.undo_resection(gpu, id),
                        ResectionAction::Reset => self.reset_resection(gpu, id),
                    }
                }
            }
        }

        let had_pending = FileStage::has_pending();

        FileStage::on_lines(|lines| {
            let line = LineBuffer::new(gpu, &lines, &self.colormap, controller.settings());

            self.volume = controller.settings().volume;
            self.index_buffer_size = controller.settings().index_buffer_size;

            if let Some(volume) = self
                .volumes
                .iter()
                .max_by_key(|volume| volume.size().element_product())
            {
                line.set_transform(gpu, &volume.transform());
            }

            self.line = Some(line);

            self.changed = true;

            controller.focus_tractography_tab();
        });

        FileStage::on_track_scalars(|track_scalars| {
            if let Some(line) = &mut self.line {
                for scalar in track_scalars {
                    line.set_scalar(gpu, scalar);
                }

                self.changed = true;
            }
        });

        FileStage::on_volumes(|volumes| {
            let mut loaded_volume = false;
            let mut loaded_mask = false;

            for volume in &volumes {
                if volume.name().contains("mask") {
                    self.masks.push(VolumeMaskBuffer::new(gpu, volume));
                    loaded_mask = true;
                } else {
                    self.volumes
                        .push(VolumeFractionBuffer::new(gpu, volume, &self.colormap));
                    loaded_volume = true;
                }
            }

            if let Some(volume) = self
                .volumes
                .iter()
                .max_by_key(|volume| volume.size().element_product())
            {
                if let Some(line) = &self.line {
                    line.set_transform(gpu, &volume.transform());
                }
            }

            self.changed = true;

            // Volumes take priority: a batch can contain both (e.g. a folder
            // with a "mask" file alongside regular ones), but only one tab
            // can be focused.
            if loaded_volume {
                controller.focus_volumes_tab();
            } else if loaded_mask {
                controller.focus_masks_tab();
            }
        });

        FileStage::on_hdris(|hdris| {
            for hdri in hdris {
                self.hdri.import(gpu, hdri);
            }

            self.changed = true;
        });

        // The queue held files this frame and they've now been built into GPU
        // resources - drop the loading spinner.
        if had_pending {
            FileStage::finish_loading();
        }

        // Rotation is driven by the same shift+drag gesture as the tractography
        // light (Light::yaw) rather than its own slider, so the environment
        // rotates in lockstep with it.
        self.hdri.settings_mut().rotation = controller.light().yaw() / (2.0 * PI);
        let settings = controller.settings();
        self.hdri
            .update_settings(gpu, settings.accumulate, settings.lookup_jitter);
        self.crop.update_settings(gpu);
        let mm_per_voxel = self.line.as_ref().map_or(1.0, |line| {
            line.bounds().scale().max_element() / controller.settings().volume.max(1) as f32
        });
        self.tractography.update(gpu, controller, mm_per_voxel);

        if let Some(line) = &self.line {
            line.update_settings(gpu);
        }
        for volume in &self.volumes {
            volume.update_settings(gpu);
        }

        // Rebuild the tractography acceleration structure when the voxel
        // resolution or index-buffer budget changed (this used to rebuild the
        // whole `Frame` in `Surface::maybe_resize`). Also grow the index
        // buffer when the last voxelization reported it overflowed.
        if let Some(line) = &mut self.line {
            let required = line.voxel_index().required_index_size();
            if required > controller.settings().index_buffer_size {
                controller.settings_mut().index_buffer_size = required.next_power_of_two();
            }

            let settings = controller.settings();

            if settings.volume != self.volume
                || settings.index_buffer_size != self.index_buffer_size
            {
                line.resize(gpu, settings);
                self.volume = settings.volume;
                self.index_buffer_size = settings.index_buffer_size;
                self.changed = true;
            } else {
                // Only kick off a fresh readback on the path that isn't about
                // to tear down this VoxelIndexBuffer, mirroring the old guard in
                // `Surface::maybe_resize`.
                line.voxel_index().refresh_required_index_size(gpu);
            }
        }

        self.sync_physical_volume(gpu, controller);

        if self.radiance.is_some() {
            self.hdri.bake(gpu, controller.radiance().lobes());
        }
    }

    /// Keep the single shared `physical_volume` + its `radiance` cascade (and,
    /// in overlay mode, the extra `radiance_lines` cascade) sized/oriented to the
    /// scene. Reference: the largest volume fraction if there is one, otherwise
    /// a `settings.volume`³ box around the lines so a lines-only scene still gets
    /// full cascade lighting. `physical_volume` / `radiance` realloc only when
    /// that reference changes; `radiance_lines` follows the render mode. Any
    /// (re)allocation flags `changed` so frame accumulation resets.
    fn sync_physical_volume(&mut self, gpu: &Gpu, controller: &Controller) {
        let reference = self
            .volumes
            .iter()
            .max_by_key(|volume| volume.size().element_product())
            .map(|volume| (volume.size(), volume.transform()))
            .or_else(|| {
                self.line.as_ref().map(|line| {
                    (
                        UVec3::splat(controller.settings().volume.max(1)),
                        line.bounds().transform().inverse(),
                    )
                })
            });

        let lightmap_resolution = controller.radiance().lightmap_resolution().max(1);
        let has_volume = !self.volumes.is_empty();
        let has_line = self.line.is_some();
        let mode = controller.settings().render_mode;

        // Scale the reference volume so its longest axis hits the requested probe
        // count, keeping aspect ratio.
        let radiance = |size: UVec3| {
            let scale = lightmap_resolution as f32 / size.max_element().max(1) as f32;
            let dims = (size.as_vec3() * scale).round().as_uvec3().max(UVec3::ONE);
            GaussianRadianceBuffer::new(gpu, dims)
        };

        let key = reference
            .map(|(size, transform)| (size, transform, lightmap_resolution, has_volume, has_line));

        if key != self.physical_key {
            match reference {
                Some((size, transform)) => {
                    let volume = PhysicalVolume::new(gpu, size, transform);
                    self.radiance = Some(radiance(size));
                    self.physical_volume = Some(volume);
                }
                None => {
                    self.physical_volume = None;
                    self.radiance = None;
                }
            }
            self.radiance_lines = None;
            self.physical_key = key;
            self.cascade_key = None;
            self.changed = true;
        }

        let lobes = controller.radiance().lobes();
        let cascade_key = Some((has_volume, has_line, mode, lobes));
        if cascade_key == self.cascade_key {
            return;
        }

        // The separate line cascade only earns its keep in overlay with both a
        // volume (to exclude) and lines present.
        let split = mode == RenderMode::Overlay && has_volume && has_line;

        match (split, reference) {
            (true, Some((size, _))) if self.radiance_lines.is_none() => {
                self.radiance_lines = Some(radiance(size));
            }
            (false, _) => self.radiance_lines = None,
            _ => {}
        }

        if let Some(rad) = &self.radiance {
            let (volume, lines) = if split {
                (true, false)
            } else {
                (has_volume, has_line)
            };
            rad.set_cascade_opts(gpu, volume, lines, lobes);
        }
        if let Some(rad) = &self.radiance_lines {
            rad.set_cascade_opts(gpu, false, true, lobes);
        }

        self.cascade_key = cascade_key;
        self.changed = true;
    }

    /// Adds `voxel` to the resection mask for the volume with `volume_id`,
    /// creating and attaching the mask on first use.
    pub fn add_resection_voxel(&mut self, gpu: &Gpu, volume_id: u64, voxel: UVec3) {
        let Some(volume) = self
            .volumes
            .iter_mut()
            .find(|v| v.settings().id == volume_id)
        else {
            return;
        };

        let mask_name = format!("Resection ({})", volume.settings().name);
        let mask_index = match self
            .masks
            .iter()
            .position(|m| m.settings().name == mask_name)
        {
            Some(index) => index,
            None => {
                let mask = VolumeMaskBuffer::empty(gpu, mask_name, volume.size());
                self.masks.push(mask);
                self.masks.len() - 1
            }
        };

        self.masks[mask_index].set_voxel(gpu, voxel, 1.0);
        volume.settings_mut().mask = mask_index;
        volume.settings_mut().masked = true;
        self.pending_change = true;
    }

    /// Adds every voxel within `radius` of `center` to the resection mask,
    /// recording the step so it can be undone or reset.
    pub fn add_resection_sphere(&mut self, gpu: &Gpu, volume_id: u64, center: UVec3, radius: u32) {
        let Some(volume) = self
            .volumes
            .iter_mut()
            .find(|v| v.settings().id == volume_id)
        else {
            return;
        };

        let mask_name = format!("Resection ({})", volume.settings().name);
        let mask_index = match self
            .masks
            .iter()
            .position(|m| m.settings().name == mask_name)
        {
            Some(index) => index,
            None => {
                let mask = VolumeMaskBuffer::empty(gpu, mask_name, volume.size());
                self.masks.push(mask);
                self.masks.len() - 1
            }
        };

        let mask = &self.masks[mask_index];
        let r = radius as i32;
        for dz in -r..=r {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dy * dy + dz * dz > r * r {
                        continue;
                    }
                    let p = center.as_ivec3() + IVec3::new(dx, dy, dz);
                    if p.cmplt(IVec3::ZERO).any() {
                        continue;
                    }
                    mask.set_voxel(gpu, p.as_uvec3(), 1.0);
                }
            }
        }

        volume.settings_mut().mask = mask_index;
        volume.settings_mut().masked = true;
        self.resection_history
            .entry(volume_id)
            .or_default()
            .push((center, radius));
        self.pending_change = true;
    }

    pub fn resection_spheres(&self, volume_id: u64) -> &[(UVec3, u32)] {
        self.resection_history
            .get(&volume_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn has_resection_history(&self, volume_id: u64) -> bool {
        self.resection_history
            .get(&volume_id)
            .is_some_and(|history| !history.is_empty())
    }

    /// Undoes the last resection sphere on the volume with `volume_id`,
    /// preserving voxels that remain covered by earlier spheres.
    pub fn undo_resection(&mut self, gpu: &Gpu, volume_id: u64) {
        let Some((center, radius)) = self
            .resection_history
            .get_mut(&volume_id)
            .and_then(Vec::pop)
        else {
            return;
        };

        let Some(volume) = self.volumes.iter().find(|v| v.settings().id == volume_id) else {
            return;
        };
        let mask_name = format!("Resection ({})", volume.settings().name);
        let Some(mask) = self.masks.iter().find(|m| m.settings().name == mask_name) else {
            return;
        };

        let remaining = self
            .resection_history
            .get(&volume_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        let r = radius as i32;
        for dz in -r..=r {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dy * dy + dz * dz > r * r {
                        continue;
                    }
                    let p = center.as_ivec3() + IVec3::new(dx, dy, dz);
                    if p.cmplt(IVec3::ZERO).any() {
                        continue;
                    }
                    let covered = remaining.iter().any(|&(c, rad)| {
                        let d = p - c.as_ivec3();
                        d.length_squared() <= (rad as i32) * (rad as i32)
                    });
                    if !covered {
                        mask.set_voxel(gpu, p.as_uvec3(), 0.0);
                    }
                }
            }
        }

        self.changed = true;
    }

    /// Clears the entire resection mask and history for the volume with `volume_id`.
    pub fn reset_resection(&mut self, gpu: &Gpu, volume_id: u64) {
        self.resection_history.remove(&volume_id);

        let Some(volume) = self.volumes.iter().find(|v| v.settings().id == volume_id) else {
            return;
        };
        let mask_name = format!("Resection ({})", volume.settings().name);
        if let Some(mask) = self
            .masks
            .iter_mut()
            .find(|m| m.settings().name == mask_name)
        {
            mask.clear(gpu);
            self.changed = true;
        }
    }

    pub fn changed(&self) -> bool {
        self.changed
    }

    /// The fractions the volume is classified from, at most [`SLOTS`].
    pub fn visible_volumes(&self) -> Vec<&VolumeFractionBuffer> {
        self.volumes
            .iter()
            .filter(|volume| volume.settings().visible)
            .take(SLOTS)
            .collect()
    }
}
