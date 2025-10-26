use crate::framebuffer::Framebuffer;

/// Procedural skybox: solid dark color with sprinkled stars.
pub struct Skybox {
    pub star_density: f32,
    pub star_size: f32,
    pub base_top: u32,
    pub base_horizon: u32,
    pub seed: u32,
}

impl Skybox {
    pub fn new() -> Self {
        Skybox {
            star_density: 0.0035,
            star_size: 1.0,
            base_top: 0x0B0F1D,
            base_horizon: 0x0B0F1D,
            seed: 1337,
        }
    }

    /// Draw a solid dark sky with sprinkled stars (fast screen-space LCG).
    pub fn draw(&self, fb: &mut Framebuffer, _fov_y: f32, yaw: f32, pitch: f32) {
        // 1) Flat background (single dark tone)
        let bg = self.base_top;
        let total = fb.width * fb.height;
        for i in 0..total {
            fb.buffer[i] = bg;
            fb.zbuffer[i] = f32::INFINITY;
        }

        // 2) Sprinkle stars uniformly in screen space (fast, no moiré)
        let star_count = ((total as f32) * self.star_density).round() as usize;

        // LCG random (deterministic but depends on camera orientation)
        let mut s: u32 = self.seed ^ yaw.to_bits() ^ pitch.to_bits() ^ (total as u32).rotate_left(13);
        let mut next_u32 = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };

        #[inline]
        fn put_star(fb: &mut Framebuffer, x: usize, y: usize, col: u32) {
            let idx = y * fb.width + x;
            fb.buffer[idx] = col;
            fb.zbuffer[idx] = f32::INFINITY;
        }

        for _ in 0..star_count {
            let rx = next_u32() as usize % fb.width;
            let ry = next_u32() as usize % fb.height;
            let r = 200 + (next_u32() % 55) as u32;
            let g = 210 + (next_u32() % 45) as u32;
            let b = 235 + (next_u32() % 20) as u32;
            let col = (r << 16) | (g << 8) | b;
            put_star(fb, rx, ry, col);
            if (next_u32() & 0x7) == 0 {
                if rx + 1 < fb.width { put_star(fb, rx + 1, ry, col); }
                if ry + 1 < fb.height { put_star(fb, rx, ry + 1, col); }
            }
        }
    }
}