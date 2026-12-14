#[derive(Debug, Clone, Copy, Default)]
pub struct ResectionMetrics {
    pub total_brain_cm3: f64,
    pub total_tumor_cm3: f64,
    pub brain_removed_cm3: f64,
    pub brain_removed_pct: f64,
    pub tumor_removed_cm3: f64,
    pub tumor_removed_pct: f64,
    pub tumor_left_cm3: f64,
    pub healthy_removed_cm3: f64,
    pub min_sdf_mm: Option<f32>,
    pub near_tumor_warning: bool,
}

impl ResectionMetrics {
    /// Mirrors `compute_metrics` from `metrics.py`.
    /// - `brain_u8`, `tumor_u8`: `[0..255]` fractional occupancy slices
    /// - `resected_frac`: `[0.0..1.0]` per-voxel removed fraction (`1.0` = removed, `0.0` = untouched)
    /// - `voxel_mm`: isotropic voxel spacing in mm (e.g. `1.0`)
    /// - `sdf_mm`: optional `tumor_sdf_mask` values in mm (negative inside, `0` at boundary)
    /// - `binary`: `false` uses `val / 255.0` fractional occupancy; `true` thresholds at `>= 128`
    pub fn compute(
        brain_u8: &[u8],
        tumor_u8: &[u8],
        resected_frac: &[f64],
        voxel_mm: f64,
        sdf_mm: Option<&[f32]>,
        binary: bool,
    ) -> Self {
        Self::compute_with_resections(
            brain_u8,
            tumor_u8,
            resected_frac,
            resected_frac,
            voxel_mm,
            sdf_mm,
            binary,
        )
    }

    pub fn compute_with_resections(
        brain_u8: &[u8],
        tumor_u8: &[u8],
        brain_resected_frac: &[f64],
        tumor_resected_frac: &[f64],
        voxel_mm: f64,
        sdf_mm: Option<&[f32]>,
        binary: bool,
    ) -> Self {
        let len = brain_u8
            .len()
            .min(tumor_u8.len())
            .min(brain_resected_frac.len())
            .min(tumor_resected_frac.len());
        let voxel_cm3 = voxel_mm.powi(3) / 1000.0;

        let mut total_brain_occ = 0.0_f64;
        let mut total_tumor_occ = 0.0_f64;
        let mut brain_removed_occ = 0.0_f64;
        let mut tumor_removed_occ = 0.0_f64;
        let mut healthy_removed_occ = 0.0_f64;

        for i in 0..len {
            let b = if binary {
                if brain_u8[i] >= 128 {
                    1.0
                } else {
                    0.0
                }
            } else {
                brain_u8[i] as f64 / 255.0
            };

            let t = if binary {
                if tumor_u8[i] >= 128 {
                    1.0
                } else {
                    0.0
                }
            } else {
                tumor_u8[i] as f64 / 255.0
            };

            let brain_resected = brain_resected_frac[i].clamp(0.0, 1.0);
            let tumor_resected = tumor_resected_frac[i].clamp(0.0, 1.0);

            total_brain_occ += b;
            total_tumor_occ += t;
            brain_removed_occ += b * brain_resected;
            tumor_removed_occ += t * tumor_resected;
            healthy_removed_occ += b * (1.0 - t) * brain_resected;
        }

        let total_brain_cm3 = total_brain_occ * voxel_cm3;
        let total_tumor_cm3 = total_tumor_occ * voxel_cm3;
        let brain_removed_cm3 = brain_removed_occ * voxel_cm3;
        let tumor_removed_cm3 = (tumor_removed_occ * voxel_cm3).clamp(0.0, total_tumor_cm3);
        let healthy_removed_cm3 = healthy_removed_occ * voxel_cm3;

        let brain_removed_pct = if total_brain_cm3 > 0.0 {
            (brain_removed_cm3 / total_brain_cm3) * 100.0
        } else {
            0.0
        };

        let tumor_removed_pct = if total_tumor_cm3 > 0.0 {
            (tumor_removed_cm3 / total_tumor_cm3) * 100.0
        } else {
            0.0
        };

        let tumor_left_cm3 = total_tumor_cm3 - tumor_removed_cm3;

        // S4: check proximity to tumor boundary (<= 5.0 mm) over resected/active voxels if SDF is provided
        let min_sdf_mm = sdf_mm.and_then(|sdf| {
            let n = sdf
                .len()
                .min(brain_resected_frac.len())
                .min(tumor_resected_frac.len());
            let mut min_d: Option<f32> = None;
            for i in 0..n {
                if brain_resected_frac[i] > 0.0 || tumor_resected_frac[i] > 0.0 {
                    let d = sdf[i];
                    if d.is_finite() {
                        min_d = Some(min_d.map_or(d, |cur: f32| cur.min(d)));
                    }
                }
            }

            min_d
        });

        let near_tumor_warning = min_sdf_mm.map_or(false, |d| d <= 5.0);

        Self {
            total_brain_cm3,
            total_tumor_cm3,
            brain_removed_cm3,
            brain_removed_pct,
            tumor_removed_cm3,
            tumor_removed_pct,
            tumor_left_cm3,
            healthy_removed_cm3,
            min_sdf_mm,
            near_tumor_warning,
        }
    }

    /// Carves a sphere of `radius_mm` around `(cz, cy, cx)` on a 3D grid `[nz, ny, nx]` with `voxel_mm`.
    pub fn apply_mock_sphere(
        resected_frac: &mut [f64],
        shape: [usize; 3],
        center_vox: [f64; 3],
        radius_mm: f64,
        voxel_mm: f64,
    ) {
        let [nz, ny, nx] = shape;
        if resected_frac.len() != nz * ny * nx || voxel_mm <= 0.0 {
            return;
        }
        let r2 = radius_mm * radius_mm;

        for z in 0..nz {
            let dz = (z as f64 - center_vox[0]) * voxel_mm;
            let dz2 = dz * dz;
            for y in 0..ny {
                let dy = (y as f64 - center_vox[1]) * voxel_mm;
                let dy2 = dy * dy;
                for x in 0..nx {
                    let dx = (x as f64 - center_vox[2]) * voxel_mm;
                    let dx2 = dx * dx;
                    if dz2 + dy2 + dx2 <= r2 {
                        let idx = (z * ny + y) * nx + x;
                        resected_frac[idx] = 1.0;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ResectionMetrics;

    #[test]
    fn conserves_tumor_volume_and_separates_healthy_brain() {
        let brain = [204, 204];
        let tumor = [0, 128];
        let resected = [1.0, 1.0];

        let metrics = ResectionMetrics::compute(&brain, &tumor, &resected, 10.0, None, false);

        let tumor_weight = 128.0 / 255.0;
        let expected_brain_removed = 0.8 + 0.8;
        let expected_healthy_removed = 0.8 + 0.8 * (1.0 - tumor_weight);
        assert!((metrics.brain_removed_cm3 - expected_brain_removed).abs() < 1e-12);
        assert_eq!(metrics.brain_removed_pct, 100.0);
        assert!((metrics.healthy_removed_cm3 - expected_healthy_removed).abs() < 1e-12);
        assert!(metrics.brain_removed_cm3 >= metrics.healthy_removed_cm3);
        assert_eq!(metrics.tumor_removed_pct, 100.0);
        assert_eq!(metrics.tumor_left_cm3, 0.0);
        assert!(
            (metrics.tumor_removed_pct
                - metrics.tumor_removed_cm3 / metrics.total_tumor_cm3 * 100.0)
                .abs()
                < 1e-12
        );
        assert!(
            (metrics.tumor_removed_cm3 + metrics.tumor_left_cm3 - metrics.total_tumor_cm3).abs()
                < 1e-12
        );
    }

    #[test]
    fn healthy_only_resection_leaves_tumor_metrics_unchanged() {
        let brain = [255, 255];
        let tumor = [0, 255];
        let resected = [1.0, 0.0];

        let metrics = ResectionMetrics::compute(&brain, &tumor, &resected, 1.0, None, true);

        assert_eq!(metrics.brain_removed_cm3, 0.001);
        assert_eq!(metrics.tumor_removed_pct, 0.0);
        assert_eq!(metrics.tumor_left_cm3, 0.001);
        assert_eq!(metrics.healthy_removed_cm3, 0.001);
    }

    #[test]
    fn brain_resection_does_not_change_tumor_metrics() {
        let brain = [255, 255];
        let tumor = [0, 255];
        let brain_resected = [0.0, 1.0];
        let tumor_resected = [0.0, 0.0];

        let metrics = ResectionMetrics::compute_with_resections(
            &brain,
            &tumor,
            &brain_resected,
            &tumor_resected,
            1.0,
            None,
            true,
        );

        assert_eq!(metrics.brain_removed_cm3, 0.001);
        assert_eq!(metrics.tumor_removed_pct, 0.0);
        assert_eq!(metrics.tumor_left_cm3, 0.001);

        let tumor_metrics = ResectionMetrics::compute_with_resections(
            &brain,
            &[0, 255],
            &[0.0, 0.0],
            &[0.0, 1.0],
            1.0,
            None,
            true,
        );
        assert_eq!(tumor_metrics.tumor_removed_pct, 100.0);
        assert_eq!(tumor_metrics.tumor_left_cm3, 0.0);
    }
}
