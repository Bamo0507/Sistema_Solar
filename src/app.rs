use nalgebra_glm as glm;
use glm::{Mat4, Vec3, Vec4};
use minifb::{Key, Window};
use std::time::Instant;

use std::collections::HashSet;

use rayon::prelude::*;

use crate::camera::Camera;
use crate::color::Color;
use crate::framebuffer::Framebuffer;
use crate::obj::Obj;
use crate::skybox::Skybox;
use crate::vertex::Vertex;
use crate::shaders::{self, PlanetShader};
use crate::{triangle, Uniforms};

use std::f32::consts;

#[inline]
fn create_model_matrix(translation: Vec3, scale: f32, rotation: Vec3) -> Mat4 {
    let (sin_x, cos_x) = rotation.x.sin_cos();
    let (sin_y, cos_y) = rotation.y.sin_cos();
    let (sin_z, cos_z) = rotation.z.sin_cos();

    let rotation_matrix_x = Mat4::new(
        1.0,  0.0,    0.0,   0.0,
        0.0,  cos_x, -sin_x, 0.0,
        0.0,  sin_x,  cos_x, 0.0,
        0.0,  0.0,    0.0,   1.0,
    );
    let rotation_matrix_y = Mat4::new(
        cos_y,  0.0,  sin_y, 0.0,
        0.0,    1.0,  0.0,   0.0,
        -sin_y, 0.0,  cos_y, 0.0,
        0.0,    0.0,  0.0,   1.0,
    );
    let rotation_matrix_z = Mat4::new(
        cos_z, -sin_z, 0.0, 0.0,
        sin_z,  cos_z, 0.0, 0.0,
        0.0,    0.0,  1.0, 0.0,
        0.0,    0.0,  0.0, 1.0,
    );
    let rotation_matrix = rotation_matrix_z * rotation_matrix_y * rotation_matrix_x;

    Mat4::new(
        scale, 0.0,   0.0,   translation.x,
        0.0,   scale, 0.0,   translation.y,
        0.0,   0.0,   scale, translation.z,
        0.0,   0.0,   0.0,   1.0,
    ) * rotation_matrix
}

/// Depth-aware 2D line (for trails)
#[inline]
fn draw_line_2d_depth(
    fb: &mut Framebuffer,
    mut x0: isize, mut y0: isize,
    x1: isize, y1: isize,
    color: u32,
    depth: f32,
) {
    let (w, h) = (fb.width as isize, fb.height as isize);
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && y0 >= 0 && x0 < w && y0 < h {
            fb.plot(x0 as usize, y0 as usize, color, depth);
        }
        if x0 == x1 && y0 == y1 { break; }
        let e2 = 2 * err;
        if e2 >= dy { err += dy; x0 += sx; }
        if e2 <= dx { err += dx; y0 += sy; }
    }
}

/// Screen-space additive line (ignores zbuffer), for warp overlay.
#[inline]
fn draw_line_2d_add_noz(
    fb: &mut Framebuffer,
    mut x0: isize, mut y0: isize,
    x1: isize, y1: isize,
    color: u32,
) {
    let (w, h) = (fb.width as isize, fb.height as isize);
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && y0 >= 0 && x0 < w && y0 < h {
            fb.blend_add(x0 as usize, y0 as usize, color);
        }
        if x0 == x1 && y0 == y1 { break; }
        let e2 = 2 * err;
        if e2 >= dy { err += dy; x0 += sx; }
        if e2 <= dx { err += dx; y0 += sy; }
    }
}

/// Screen-space depth-tested edge with linear depth interpolation (for panel lines)
#[inline]
fn draw_edge_screen_depth(
    fb: &mut Framebuffer,
    ax: f32, ay: f32, az: f32,
    bx: f32, by: f32, bz: f32,
    color: u32,
) {
    let dx = bx - ax;
    let dy = by - ay;
    let steps = dx.abs().max(dy.abs()).ceil() as i32;
    if steps <= 0 { return; }
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (ax + dx * t).round() as isize;
        let y = (ay + dy * t).round() as isize;
        let z = az + (bz - az) * t;
        if x >= 0 && y >= 0 && (x as usize) < fb.width && (y as usize) < fb.height {
            fb.plot(x as usize, y as usize, color, z);
        }
    }
}

/// Project a world position to screen (for trail points)
#[inline]
fn project_to_screen(
    view: &Mat4,
    proj: &Mat4,
    screen: (f32, f32),
    world_pos: Vec3,
) -> Option<(isize, isize)> {
    let p = glm::vec4(world_pos.x, world_pos.y, world_pos.z, 1.0);
    let v = view * p;
    let c = proj * v;
    if c.w.abs() < 1e-6 { return None; }
    let ndc = glm::vec3(c.x / c.w, c.y / c.w, c.z / c.w);
    if ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < -1.0 || ndc.z > 1.0 {
        return None;
    }
    let (sw, sh) = screen;
    let sx = (ndc.x * 0.5 + 0.5) * sw;
    let sy = (1.0 - (ndc.y * 0.5 + 0.5)) * sh;
    Some((sx.round() as isize, sy.round() as isize))
}

/// Conservative view-frustum test for a bounding sphere in VIEW space.
#[inline]
fn is_sphere_visible(
    view: &Mat4,
    fov_y: f32,
    aspect: f32,
    near: f32,
    far: f32,
    world_center: Vec3,
    world_radius: f32,
) -> bool {
    let p = glm::vec4(world_center.x, world_center.y, world_center.z, 1.0);
    let v = view * p;
    let (xv, yv, zv) = (v.x, v.y, v.z);
    let depth = -zv;

    if depth + world_radius <= near { return false; }
    if depth - world_radius >= far  { return false; }

    let tan_half_y = (fov_y * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let max_x = depth * tan_half_x + world_radius;
    let min_x = -max_x;
    let max_y = depth * tan_half_y + world_radius;
    let min_y = -max_y;

    if xv < min_x { return false; }
    if xv > max_x { return false; }
    if yv < min_y { return false; }
    if yv > max_y { return false; }

    true
}

/* ==== App ============================================================== */

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inspect { All, Star, Rocky, Gas, Lava, Verdant, GasGold }

pub struct App {
    // camera & view
    camera: Camera,
    pub fov_y: f32,
    near: f32,
    far: f32,

    // assets
    skybox: Skybox,
    sphere_arrays: Vec<Vertex>,
    ring_arrays: Vec<Vertex>,
    spaceship_arrays: Vec<Vertex>,
    spaceship_scale: f32,

    // state
    start_time: Instant,
    last_frame_time: Instant,
    inspect: Inspect,
    prev_inspect: Inspect,

    // trails
    rocky_trail: Vec<Vec3>,
    gas_trail: Vec<Vec3>,
    lava_trail: Vec<Vec3>,
    verdant_trail: Vec<Vec3>,
    gas_gold_trail: Vec<Vec3>,
    max_trail_len: usize,

    // layout constants
    star_scale: f32,

    rocky_orbit: f32,
    rocky_scale: f32,
    rocky_orbit_speed: f32,
    rocky_spin_speed: f32,

    gas_orbit_rel: f32,
    gas_scale: f32,
    gas_orbit_speed: f32,
    gas_spin_speed: f32,

    lava_orbit_rel: f32,
    lava_scale: f32,
    lava_orbit_speed: f32,
    lava_spin_speed: f32,

    verdant_orbit_rel: f32,
    verdant_scale: f32,
    verdant_orbit_speed: f32,
    verdant_spin_speed: f32,

    gas_gold_orbit_rel: f32,
    gas_gold_scale: f32,
    gas_gold_orbit_speed: f32,
    gas_gold_spin_speed: f32,

    ambient_planet: f32,

    // warp animation state
    warp_active: bool,
    warp_t: f32,
    warp_duration: f32,
    warp_from: Inspect,
    warp_to: Inspect,
    warp_seed: u32,
    pending_inspect: Option<Inspect>,

    // hotkey/warp debounce state
    prev_keys: HashSet<Key>,
    warp_cooldown: f32,
}

impl App {
    pub fn new() -> Self {
        let skybox = Skybox::new();
        let sphere = Obj::load("assets/models/sphere.obj").expect("Failed to load sphere");
        let ring   = Obj::load("assets/models/ring.obj").expect("Failed to load ring.obj");
        let spaceship = Obj::load("assets/models/spaceship.obj").expect("Failed to load spaceship.obj");

        Self {
            camera: Camera::new(3200.0),
            fov_y: 60.0_f32.to_radians(),
            near: 50.0,
            far: 8000.0,

            skybox,
            sphere_arrays: sphere.get_vertex_array(),
            ring_arrays: ring.get_vertex_array(),
            spaceship_arrays: spaceship.get_vertex_array(),
            spaceship_scale: 36.0,

            start_time: Instant::now(),
            last_frame_time: Instant::now(),
            inspect: Inspect::All,
            prev_inspect: Inspect::All,

            rocky_trail: Vec::new(),
            gas_trail: Vec::new(),
            lava_trail: Vec::new(),
            verdant_trail: Vec::new(),
            gas_gold_trail: Vec::new(),
            max_trail_len: 500,

            star_scale: 110.0,

            rocky_orbit: 380.0,
            rocky_scale: 52.0,
            rocky_orbit_speed: 0.55,
            rocky_spin_speed: 0.9,

            gas_orbit_rel: 700.0,
            gas_scale: 140.0,
            gas_orbit_speed: 0.32,
            gas_spin_speed: 0.5,

            lava_orbit_rel: 180.0,
            lava_scale: 44.0,
            lava_orbit_speed: 0.68,
            lava_spin_speed: 1.1,

            verdant_orbit_rel: 320.0,
            verdant_scale: 48.0,
            verdant_orbit_speed: 0.47,
            verdant_spin_speed: 0.8,

            gas_gold_orbit_rel: 1280.0,
            gas_gold_scale: 120.0,
            gas_gold_orbit_speed: 0.27,
            gas_gold_spin_speed: 0.45,

            ambient_planet: 0.38,

            // warp init
            warp_active: false,
            warp_t: 0.0,
            warp_duration: 1.2,
            warp_from: Inspect::All,
            warp_to: Inspect::All,
            warp_seed: 1,
            pending_inspect: None,
            prev_keys: HashSet::new(),
            warp_cooldown: 0.0,
        }
    }

    #[inline] fn center_on_circle(&self, radius: f32, theta: f32) -> Vec3 {
        Vec3::new(radius * theta.cos(), 0.0, -radius * theta.sin())
    }

    #[inline] fn lerp(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }
    #[inline] fn lerp3(a: Vec3, b: Vec3, t: f32) -> Vec3 { a + (b - a) * t }
    #[inline] fn ease_in_out_cubic(x: f32) -> f32 { if x < 0.5 { 4.0 * x * x * x } else { 1.0 - ((-2.0 * x + 2.0).powi(3) * 0.5) } }

    fn request_warp(&mut self, to: Inspect) {
        // Debounce: if cooling down and not currently warping, ignore request
        if self.warp_cooldown > 0.0 && !self.warp_active { return; }
        // If a warp is already running, queue the next target to avoid overlapping transitions
        if self.warp_active {
            // If it's already queued and identical, keep it; else replace
            self.pending_inspect = Some(to);
            return;
        }
        // If we're already at 'to' and not warping, nothing to do
        if self.inspect == to { return; }
        self.start_warp(to);
    }

    fn start_warp(&mut self, to: Inspect) {
        // Start a new warp safely. Do not allow re-entry; caller ensures not active.
        self.warp_active = true;
        self.warp_t = 0.0;
        self.warp_duration = 0.6; // tweak 0.4–0.8
        self.warp_from = self.inspect;
        self.warp_to = to;
        // seed overlay randomness from time
        let us = self.start_time.elapsed().as_micros() as u32;
        self.warp_seed = us.wrapping_mul(1664525).wrapping_add(1013904223);
    }

    pub fn handle_hotkeys(&mut self, window: &Window, dt: f32) {
        // cooldown ticks down even if no input
        if self.warp_cooldown > 0.0 {
            self.warp_cooldown = (self.warp_cooldown - dt).max(0.0);
        }

        // helper: rising-edge detection
        let mut pressed = |k: Key, prev: &HashSet<Key>| -> bool {
            window.is_key_down(k) && !prev.contains(&k)
        };

        // snapshot previous keys (clone small set)
        let prev = self.prev_keys.clone();

        // queue targets on discrete key presses only (not while holding)
        if pressed(Key::Key0, &prev) { self.request_warp(Inspect::All); }
        if pressed(Key::Key1, &prev) { self.request_warp(Inspect::Star); }
        if pressed(Key::Key2, &prev) { self.request_warp(Inspect::Rocky); }
        if pressed(Key::Key3, &prev) { self.request_warp(Inspect::Gas); }
        if pressed(Key::Key4, &prev) { self.request_warp(Inspect::Lava); }
        if pressed(Key::Key5, &prev) { self.request_warp(Inspect::Verdant); }
        if pressed(Key::Key6, &prev) { self.request_warp(Inspect::GasGold); }

        // update prev_keys for next frame
        self.prev_keys.clear();
        for k in [Key::Key0,Key::Key1,Key::Key2,Key::Key3,Key::Key4,Key::Key5,Key::Key6] {
            if window.is_key_down(k) { self.prev_keys.insert(k); }
        }

        // if inspect changed (and not currently warping), snap zoom once
        if self.inspect != self.prev_inspect && !self.warp_active {
            let focus_radius = match self.inspect {
                Inspect::Star     => self.star_scale * 1.30,
                Inspect::Rocky    => self.rocky_scale * 1.20,
                Inspect::Gas      => self.gas_scale * 1.20,
                Inspect::Lava     => self.lava_scale * 1.20,
                Inspect::Verdant  => self.verdant_scale * 1.20,
                Inspect::GasGold  => self.gas_gold_scale * 1.20,
                Inspect::All      => 1000.0,
            };
            let inspect_zoom = if self.inspect == Inspect::All { 1.0 } else { 1.35 };
            self.camera.frame_radius(focus_radius * inspect_zoom);
            self.prev_inspect = self.inspect;
        }
    }

    pub fn frame(&mut self, framebuffer: &mut Framebuffer, window: &Window) {
        // input
        self.camera.update_input(window);

        // delta time for animations (warp, etc.)
        let now = Instant::now();
        let mut dt = (now - self.last_frame_time).as_secs_f32();
        if !dt.is_finite() { dt = 0.0; }
        dt = dt.clamp(0.0, 0.1);
        self.last_frame_time = now;

        self.handle_hotkeys(window, dt);

        // time: keep ORBITS continuous always; optionally freeze only spin/animated layers when inspecting
        let t_real = self.start_time.elapsed().as_secs_f32();
        let frozen = !matches!(self.inspect, Inspect::All);
        let t_orbit = t_real;            // do NOT freeze orbit when inspecting
        let t_spin  = if frozen { 0.0 } else { t_real }; // can freeze spins/clouds if desired

        // matrices + inspect targeting with warp interpolation
        let aspect = framebuffer.width as f32 / framebuffer.height as f32;

        // Centers used for targeting
        let rocky_center_p  = self.center_on_circle(self.rocky_orbit,                             self.rocky_orbit_speed * t_orbit);
        let lava_center_p   = self.center_on_circle(self.rocky_orbit + self.lava_orbit_rel,       self.lava_orbit_speed * t_orbit);
        let verdant_center_p= self.center_on_circle(self.rocky_orbit + self.verdant_orbit_rel,    self.verdant_orbit_speed * t_orbit);
        let gas_center_p    = self.center_on_circle(self.rocky_orbit + self.gas_orbit_rel,        self.gas_orbit_speed * t_orbit);
        let gas_gold_center_p = self.center_on_circle(self.rocky_orbit + self.gas_gold_orbit_rel, self.gas_gold_orbit_speed * t_orbit);

        let target_for = |insp: Inspect| -> Vec3 {
            match insp {
                Inspect::All     => Vec3::new(0.0,0.0,0.0),
                Inspect::Star    => Vec3::new(0.0,0.0,0.0),
                Inspect::Rocky   => rocky_center_p,
                Inspect::Gas     => gas_center_p,
                Inspect::Lava    => lava_center_p,
                Inspect::Verdant => verdant_center_p,
                Inspect::GasGold => gas_gold_center_p,
            }
        };
        let radius_for = |insp: Inspect| -> f32 {
            match insp {
                Inspect::All     => 1000.0,
                Inspect::Star    => self.star_scale * 1.30,
                Inspect::Rocky   => self.rocky_scale * 1.20,
                Inspect::Gas     => self.gas_scale * 1.20,
                Inspect::Lava    => self.lava_scale * 1.20,
                Inspect::Verdant => self.verdant_scale * 1.20,
                Inspect::GasGold => self.gas_gold_scale * 1.20,
            }
        };
        let inspect_zoom = if matches!(self.inspect, Inspect::All) { 1.0 } else { 1.35 };

        let (target, ambient_for_planets) = if self.warp_active {
            self.warp_t += dt;
            let raw = (self.warp_t / self.warp_duration).clamp(0.0, 1.0);
            let s = Self::ease_in_out_cubic(raw);

            let t_from = target_for(self.warp_from);
            let t_to   = target_for(self.warp_to);
            let blended_target = Self::lerp3(t_from, t_to, s);

            let r_from = radius_for(self.warp_from) * inspect_zoom;
            let r_to   = radius_for(self.warp_to)   * inspect_zoom;
            let mut r_blend = Self::lerp(r_from, r_to, s);
            if !r_blend.is_finite() || r_blend.is_nan() || r_blend <= 0.0 { r_blend = 1000.0; }
            self.camera.frame_radius(r_blend);

            if raw >= 1.0 {
                // Finish this warp
                self.warp_active = false;
                self.inspect = self.warp_to;
                self.prev_inspect = self.inspect;

                // Snap camera to the final radius safely
                let mut safe_r_to = r_to;
                if !safe_r_to.is_finite() || safe_r_to.is_nan() || safe_r_to.is_sign_negative() {
                    safe_r_to = 1000.0;
                }
                self.camera.frame_radius(safe_r_to);

                // Add cooldown to prevent immediate re-entry and key-bounce
                self.warp_cooldown = 0.15;

                // If a new target was queued during the warp, start it now
                if let Some(next) = self.pending_inspect.take() {
                    // Avoid immediately retriggering if same as current
                    if next != self.inspect {
                        self.start_warp(next);
                    }
                }
            }
            (blended_target, 1.0)
        } else {
            let tgt = target_for(self.inspect);
            let mut amb = if matches!(self.inspect, Inspect::All) { self.ambient_planet } else { 1.0 };
            if !amb.is_finite() { amb = 1.0; }
            (tgt, amb)
        };

        let view = self.camera.view_matrix(target);
        let proj = glm::perspective(aspect, self.fov_y, self.near, self.far);
        let screen_size = (framebuffer.width as f32, framebuffer.height as f32);

        // skybox
        let (yaw, pitch) = self.camera.angles();
        self.skybox.draw(framebuffer, self.fov_y, yaw, pitch);

        // Generic unlit mesh renderer (base-color only)
        let mut render_mesh_unlit = |fb: &mut Framebuffer, uniforms: &Uniforms, verts: &[Vertex], base: Color| {
            let transformed: Vec<_> = verts.par_iter().map(|v| shaders::vertex_shader(v, uniforms)).collect();
            let tris: Vec<_> = transformed.chunks_exact(3).map(|c| [c[0].clone(), c[1].clone(), c[2].clone()]).collect();
            let frags: Vec<_> = tris.par_iter().flat_map(|tri| triangle::triangle(&tri[0], &tri[1], &tri[2], uniforms.light_dir, base, uniforms.ambient)).collect();
            for f in frags {
                let x = f.position.x as isize; let y = f.position.y as isize;
                if x >= 0 && y >= 0 && (x as usize) < fb.width && (y as usize) < fb.height {
                    fb.plot(x as usize, y as usize, f.color.to_hex(), f.depth);
                }
            }
        };

        // render the whole system
        self.draw_system(framebuffer, view, proj, screen_size, t_real, t_orbit, t_spin, ambient_for_planets, frozen, aspect);

        if self.warp_active {
            let progress = (self.warp_t / self.warp_duration).clamp(0.0, 1.0);
            self.draw_warp_overlay(framebuffer, progress);
        }
    }

    fn draw_system(
        &mut self,
        framebuffer: &mut Framebuffer,
        view: Mat4,
        proj: Mat4,
        screen_size: (f32, f32),
        t_real: f32, t_orbit: f32, t_spin: f32,
        ambient_for_planets: f32,
        frozen: bool,
        aspect: f32,
    ) {
        // ——— helpers that mirror your current render functions ———
        let mut render_planet = |fb: &mut Framebuffer, uniforms: &Uniforms, verts: &[Vertex], shader: PlanetShader, unlit: bool| {
            let transformed: Vec<_> = verts.par_iter().map(|v| shaders::vertex_shader(v, uniforms)).collect();
            let tris: Vec<_> = transformed.chunks_exact(3).map(|c| [c[0].clone(), c[1].clone(), c[2].clone()]).collect();
            let frags: Vec<_> = tris.par_iter().flat_map(|tri| triangle::triangle_planet(&tri[0], &tri[1], &tri[2], uniforms, shader, unlit)).collect();
            for f in frags {
                let x = f.position.x as isize; let y = f.position.y as isize;
                if x >= 0 && y >= 0 && (x as usize) < fb.width && (y as usize) < fb.height {
                    fb.plot(x as usize, y as usize, f.color.to_hex(), f.depth);
                }
            }
        };
        let mut render_planet_add = |fb: &mut Framebuffer, uniforms: &Uniforms, verts: &[Vertex], shader: PlanetShader, unlit: bool| {
            let transformed: Vec<_> = verts.par_iter().map(|v| shaders::vertex_shader(v, uniforms)).collect();
            let tris: Vec<_> = transformed.chunks_exact(3).map(|c| [c[0].clone(), c[1].clone(), c[2].clone()]).collect();
            let frags: Vec<_> = tris.par_iter().flat_map(|tri| triangle::triangle_planet(&tri[0], &tri[1], &tri[2], uniforms, shader, unlit)).collect();
            for f in frags {
                let x = f.position.x as isize; let y = f.position.y as isize;
                if x >= 0 && y >= 0 && (x as usize) < fb.width && (y as usize) < fb.height {
                    fb.blend_add(x as usize, y as usize, f.color.to_hex());
                }
            }
        };

        // Inserted: Generic unlit mesh renderer (base-color only)
        let mut render_mesh_unlit = |fb: &mut Framebuffer, uniforms: &Uniforms, verts: &[Vertex], base: Color| {
            // Vertex transform (parallel)
            let transformed: Vec<_> = verts.par_iter()
                .map(|v| shaders::vertex_shader(v, uniforms))
                .collect();
            // Primitive assembly
            let tris: Vec<_> = transformed
                .chunks_exact(3)
                .map(|c| [c[0].clone(), c[1].clone(), c[2].clone()])
                .collect();
            // Rasterize (unlit) in parallel
            let frags: Vec<_> = tris.par_iter()
                .flat_map(|tri| triangle::triangle(
                    &tri[0],
                    &tri[1],
                    &tri[2],
                    uniforms.light_dir,
                    base,
                    uniforms.ambient,
                ))
                .collect();
            // Write
            for f in frags {
                let x = f.position.x as isize;
                let y = f.position.y as isize;
                if x >= 0 && y >= 0 && (x as usize) < fb.width && (y as usize) < fb.height {
                    fb.plot(x as usize, y as usize, f.color.to_hex(), f.depth);
                }
            }
        };

        let is_visible = |center: Vec3, radius: f32| -> bool {
            is_sphere_visible(&view, self.fov_y, aspect, self.near, self.far, center, radius)
        };

        // ======= BEGIN: ported rendering from previous main.rs =======

        // Time/centers
        let star_pos = Vec3::new(0.0, 0.0, 0.0);
        let star_rot = Vec3::new(0.0, 0.0, 0.0);

        let rocky_center = self.center_on_circle(self.rocky_orbit, self.rocky_orbit_speed * t_orbit);
        let lava_orbit = self.rocky_orbit + self.lava_orbit_rel;
        let lava_center = self.center_on_circle(lava_orbit, self.lava_orbit_speed * t_orbit);
        let verdant_orbit = self.rocky_orbit + self.verdant_orbit_rel;
        let verdant_center = self.center_on_circle(verdant_orbit, self.verdant_orbit_speed * t_orbit);
        let gas_orbit = self.rocky_orbit + self.gas_orbit_rel;
        let gas_center = self.center_on_circle(gas_orbit, self.gas_orbit_speed * t_orbit);
        let gas_gold_orbit = self.rocky_orbit + self.gas_gold_orbit_rel;
        let gas_gold_center = self.center_on_circle(gas_gold_orbit, self.gas_gold_orbit_speed * t_orbit);


        // Inspect toggles
        let allow_star     = matches!(self.inspect, Inspect::All | Inspect::Star);
        let allow_rocky    = matches!(self.inspect, Inspect::All | Inspect::Rocky);
        let allow_gas      = matches!(self.inspect, Inspect::All | Inspect::Gas);
        let allow_lava     = matches!(self.inspect, Inspect::All | Inspect::Lava);
        let allow_verdant  = matches!(self.inspect, Inspect::All | Inspect::Verdant);
        let allow_gas_gold = matches!(self.inspect, Inspect::All | Inspect::GasGold);

        // ===== STAR =====
        let fov_y = self.fov_y; let near = self.near; let far = self.far; let aspect = aspect;
        let star_visible = is_visible(star_pos, self.star_scale * 1.30);
        if allow_star && star_visible {
            // Core
            let mm_core = create_model_matrix(star_pos, self.star_scale, star_rot);
            let u_core = Uniforms { model_matrix: mm_core, view_matrix: view, proj_matrix: proj, screen_size, light_dir: Vec3::new(0.0,-1.0,0.0), base_color: Color::from_hex(0x0A1E4A), ambient: 0.0, star_pos };
            render_planet(framebuffer, &u_core, &self.sphere_arrays, PlanetShader::StarCore, true);
            // Plasma
            let mm_plasma = create_model_matrix(star_pos, self.star_scale * 1.08, star_rot);
            let u_plasma = Uniforms { model_matrix: mm_plasma, ..u_core };
            render_planet_add(framebuffer, &u_plasma, &self.sphere_arrays, PlanetShader::StarPlasma, true);
            // Filaments
            let mm_fil = create_model_matrix(star_pos, self.star_scale * 1.06, star_rot);
            let u_fil = Uniforms { model_matrix: mm_fil, ..u_core };
            render_planet_add(framebuffer, &u_fil, &self.sphere_arrays, PlanetShader::StarFilaments, true);
            // Hotspots (opaque overlay)
            let mm_hot = create_model_matrix(star_pos, self.star_scale * 1.002, star_rot);
            let u_hot = Uniforms { model_matrix: mm_hot, ambient: if frozen { 0.0 } else { t_real }, ..u_core };
            render_planet(framebuffer, &u_hot, &self.sphere_arrays, PlanetShader::StarHotspots, true);
            // Corona
            let mm_corona = create_model_matrix(star_pos, self.star_scale * 1.30, star_rot);
            let u_corona = Uniforms { model_matrix: mm_corona, ..u_core };
            render_planet_add(framebuffer, &u_corona, &self.sphere_arrays, PlanetShader::StarCorona, true);
        }

        // ===== ROCKY (EARTH-LIKE) + MOON =====
        self.rocky_trail.push(rocky_center);
        if self.rocky_trail.len() > self.max_trail_len { self.rocky_trail.remove(0); }
        let rocky_visible = allow_rocky && is_visible(rocky_center, self.rocky_scale * 1.02);
        if rocky_visible {
            let rocky_rot = Vec3::new(0.0, -self.rocky_spin_speed * t_spin, 0.0);
            let mm_rocky = create_model_matrix(rocky_center, self.rocky_scale, rocky_rot);
            let rocky_light_dir = glm::normalize(&(rocky_center - star_pos));
            let u_earth = Uniforms { model_matrix: mm_rocky, view_matrix: view, proj_matrix: proj, screen_size, light_dir: rocky_light_dir, base_color: Color::from_hex(0x000000), ambient: ambient_for_planets, star_pos };
            render_planet(framebuffer, &u_earth, &self.sphere_arrays, PlanetShader::EarthOcean, false);
            render_planet_add(framebuffer, &u_earth, &self.sphere_arrays, PlanetShader::EarthLand, false);
            let mm_clouds = create_model_matrix(rocky_center, self.rocky_scale * 1.020, rocky_rot);
            let u_clouds = Uniforms { model_matrix: mm_clouds, ambient: if frozen { 0.0 } else { t_real }, ..u_earth };
            render_planet_add(framebuffer, &u_clouds, &self.sphere_arrays, PlanetShader::EarthClouds, true);
            let u_night = Uniforms { ambient: if frozen { 0.0 } else { t_real }, ..u_earth };
            render_planet_add(framebuffer, &u_night, &self.sphere_arrays, PlanetShader::EarthNight, true);

            // Moon
            let moon_scale: f32 = self.rocky_scale * 0.32;
            let moon_center = rocky_center + Vec3::new(self.rocky_scale * 1.8, self.rocky_scale * 0.9, 18.0);
            let moon_rot = Vec3::new(0.0, -0.6 * t_spin, 0.0);
            let mm_moon = create_model_matrix(moon_center, moon_scale, moon_rot);
            let moon_ld = glm::normalize(&(moon_center - star_pos));
            let u_moon = Uniforms { model_matrix: mm_moon, light_dir: moon_ld, ..u_earth };
            render_planet(framebuffer, &u_moon, &self.sphere_arrays, PlanetShader::MoonBase, false);
            render_planet_add(framebuffer, &u_moon, &self.sphere_arrays, PlanetShader::MoonDetail, false);
            render_planet_add(framebuffer, &u_moon, &self.sphere_arrays, PlanetShader::MoonRim, true);
            render_planet_add(framebuffer, &u_moon, &self.sphere_arrays, PlanetShader::MoonThermal, true);
        }

        // ===== LAVA ROCKY + MOON =====
        self.lava_trail.push(lava_center);
        if self.lava_trail.len() > self.max_trail_len { self.lava_trail.remove(0); }
        let lava_visible = allow_lava && is_visible(lava_center, self.lava_scale * 1.02);
        if lava_visible {
            let lava_rot = Vec3::new(0.0, -self.lava_spin_speed * t_spin, 0.0);
            let mm_lava = create_model_matrix(lava_center, self.lava_scale, lava_rot);
            let lava_ld = glm::normalize(&(lava_center - star_pos));
            let u_lava = Uniforms { model_matrix: mm_lava, view_matrix: view, proj_matrix: proj, screen_size, light_dir: lava_ld, base_color: Color::from_hex(0x000000), ambient: ambient_for_planets, star_pos };
            render_planet(framebuffer, &u_lava, &self.sphere_arrays, PlanetShader::RockLavaOcean, false);
            render_planet_add(framebuffer, &u_lava, &self.sphere_arrays, PlanetShader::RockLavaLand, false);
            let mm_lava_clouds = create_model_matrix(lava_center, self.lava_scale * 1.018, lava_rot);
            let u_lava_clouds = Uniforms { model_matrix: mm_lava_clouds, ambient: if frozen { 0.0 } else { t_real }, ..u_lava };
            render_planet_add(framebuffer, &u_lava_clouds, &self.sphere_arrays, PlanetShader::RockLavaClouds, true);
            let u_lava_night = Uniforms { ambient: if frozen { 0.0 } else { t_real }, ..u_lava };
            render_planet_add(framebuffer, &u_lava_night, &self.sphere_arrays, PlanetShader::RockLavaNight, true);

            let lava_moon_scale: f32 = self.lava_scale * 0.28;
            let lava_moon_center = lava_center + Vec3::new(self.lava_scale * 1.6, self.lava_scale * 0.7, 14.0);
            let lava_moon_rot = Vec3::new(0.0, -0.7 * t_spin, 0.0);
            let mm_lava_moon = create_model_matrix(lava_moon_center, lava_moon_scale, lava_moon_rot);
            let lava_moon_ld = glm::normalize(&(lava_moon_center - star_pos));
            let u_lava_moon = Uniforms { model_matrix: mm_lava_moon, light_dir: lava_moon_ld, ..u_lava };
            render_planet(framebuffer, &u_lava_moon, &self.sphere_arrays, PlanetShader::MoonLavaBase, false);
            render_planet_add(framebuffer, &u_lava_moon, &self.sphere_arrays, PlanetShader::MoonLavaDetail, false);
            render_planet_add(framebuffer, &u_lava_moon, &self.sphere_arrays, PlanetShader::MoonLavaRim, true);
            render_planet_add(framebuffer, &u_lava_moon, &self.sphere_arrays, PlanetShader::MoonLavaThermal, true);
        }

        // ===== VERDANT ROCKY + MOON =====
        self.verdant_trail.push(verdant_center);
        if self.verdant_trail.len() > self.max_trail_len { self.verdant_trail.remove(0); }
        let verdant_visible = allow_verdant && is_visible(verdant_center, self.verdant_scale * 1.02);
        if verdant_visible {
            let verdant_rot = Vec3::new(0.0, -self.verdant_spin_speed * t_spin, 0.0);
            let mm_verdant = create_model_matrix(verdant_center, self.verdant_scale, verdant_rot);
            let verdant_ld = glm::normalize(&(verdant_center - star_pos));
            let u_verdant = Uniforms { model_matrix: mm_verdant, view_matrix: view, proj_matrix: proj, screen_size, light_dir: verdant_ld, base_color: Color::from_hex(0x000000), ambient: ambient_for_planets, star_pos };
            render_planet(framebuffer, &u_verdant, &self.sphere_arrays, PlanetShader::RockVerdantOcean, false);
            render_planet_add(framebuffer, &u_verdant, &self.sphere_arrays, PlanetShader::RockVerdantLand, false);
            let mm_verdant_clouds = create_model_matrix(verdant_center, self.verdant_scale * 1.02, verdant_rot);
            let u_verdant_clouds = Uniforms { model_matrix: mm_verdant_clouds, ambient: if frozen { 0.0 } else { t_real }, ..u_verdant };
            render_planet_add(framebuffer, &u_verdant_clouds, &self.sphere_arrays, PlanetShader::RockVerdantClouds, true);
            let u_verdant_night = Uniforms { ambient: if frozen { 0.0 } else { t_real }, ..u_verdant };
            render_planet_add(framebuffer, &u_verdant_night, &self.sphere_arrays, PlanetShader::RockVerdantNight, true);

            let ver_moon_scale: f32 = self.verdant_scale * 0.26;
            let ver_moon_center = verdant_center + Vec3::new(self.verdant_scale * 1.7, self.verdant_scale * 0.8, 16.0);
            let ver_moon_rot = Vec3::new(0.0, -0.55 * t_spin, 0.0);
            let mm_ver_moon = create_model_matrix(ver_moon_center, ver_moon_scale, ver_moon_rot);
            let ver_moon_ld = glm::normalize(&(ver_moon_center - star_pos));
            let u_ver_moon = Uniforms { model_matrix: mm_ver_moon, light_dir: ver_moon_ld, ..u_verdant };
            render_planet(framebuffer, &u_ver_moon, &self.sphere_arrays, PlanetShader::MoonVerdantBase, false);
            render_planet_add(framebuffer, &u_ver_moon, &self.sphere_arrays, PlanetShader::MoonVerdantDetail, false);
            render_planet_add(framebuffer, &u_ver_moon, &self.sphere_arrays, PlanetShader::MoonVerdantRim, true);
            render_planet_add(framebuffer, &u_ver_moon, &self.sphere_arrays, PlanetShader::MoonVerdantThermal, true);
        }

        // ===== GAS GIANT + RING =====
        self.gas_trail.push(gas_center);
        if self.gas_trail.len() > self.max_trail_len { self.gas_trail.remove(0); }
        let ring_outer = self.gas_scale * 1.06;
        let gas_visible = allow_gas && is_visible(gas_center, ring_outer);
        if gas_visible {
            let gas_rot = Vec3::new(0.0, -self.gas_spin_speed * t_spin, 0.0);
            let mm_gas = create_model_matrix(gas_center, self.gas_scale, gas_rot);
            let gas_ld = glm::normalize(&(gas_center - star_pos));

            // Ring (base + glow)
            let tilt_x = 28.0_f32.to_radians();
            let tilt_z = 12.0_f32.to_radians();
            let ring_spin = -0.15 * t_spin;
            let ring_scale_factor: f32 = 1.0;
            let ring_glow_expand: f32 = 1.06;
            let ring_scale = self.gas_scale * ring_scale_factor;
            let ring_rot   = Vec3::new(tilt_x, ring_spin, tilt_z);

            let mm_ring = create_model_matrix(gas_center, ring_scale, ring_rot);
            let u_ring_base = Uniforms { model_matrix: mm_ring, view_matrix: view, proj_matrix: proj, screen_size, light_dir: gas_ld, base_color: Color::from_hex(0x000000), ambient: 0.0, star_pos };
            render_planet(framebuffer, &u_ring_base, &self.ring_arrays, PlanetShader::RingBase, true);
            let mm_ring_glow = create_model_matrix(gas_center, ring_scale * ring_glow_expand, ring_rot);
            let u_ring_glow = Uniforms { model_matrix: mm_ring_glow, ..u_ring_base };
            render_planet_add(framebuffer, &u_ring_glow, &self.ring_arrays, PlanetShader::RingGlow, true);

            // Sphere layers
            let u_gas_base = Uniforms { model_matrix: mm_gas, view_matrix: view, proj_matrix: proj, screen_size, light_dir: gas_ld, base_color: Color::from_hex(0x000000), ambient: (ambient_for_planets*0.85).max(0.10), star_pos };
            render_planet(framebuffer, &u_gas_base, &self.sphere_arrays, PlanetShader::GasBase, false);
            render_planet_add(framebuffer, &u_gas_base, &self.sphere_arrays, PlanetShader::GasEddies, false);
            render_planet_add(framebuffer, &Uniforms{ ambient: if frozen { 0.0 } else { t_real }, ..u_gas_base.clone() }, &self.sphere_arrays, PlanetShader::GasHighClouds, true);
            render_planet_add(framebuffer, &u_gas_base, &self.sphere_arrays, PlanetShader::GasAurora, true);
        }

        // ===== GOLD GAS GIANT + RING =====
        self.gas_gold_trail.push(gas_gold_center);
        if self.gas_gold_trail.len() > self.max_trail_len { self.gas_gold_trail.remove(0); }
        let ring2_outer = self.gas_gold_scale * 1.05;
        let gas_gold_visible = allow_gas_gold && is_visible(gas_gold_center, ring2_outer);
        if gas_gold_visible {
            let gas_gold_rot = Vec3::new(0.0, -self.gas_gold_spin_speed * t_spin, 0.0);
            let mm_gas_gold = create_model_matrix(gas_gold_center, self.gas_gold_scale, gas_gold_rot);
            let gas_gold_ld = glm::normalize(&(gas_gold_center - star_pos));

            let tilt_x2 = 21.0_f32.to_radians();
            let tilt_z2 = -8.0_f32.to_radians();
            let ring_spin2 = 0.12 * t_spin;
            let ring2_scale = self.gas_gold_scale * 1.35;
            let ring2_rot = Vec3::new(tilt_x2, ring_spin2, tilt_z2);
            let mm_ring2 = create_model_matrix(gas_gold_center, ring2_scale, ring2_rot);
            let u_ring2 = Uniforms{ model_matrix: mm_ring2, view_matrix: view, proj_matrix: proj, screen_size, light_dir: gas_gold_ld, base_color: Color::from_hex(0x000000), ambient: 0.0, star_pos };
            render_planet(framebuffer, &u_ring2, &self.ring_arrays, PlanetShader::RingGoldBase, true);
            let mm_ring2_glow = create_model_matrix(gas_gold_center, ring2_scale * 1.05, ring2_rot);
            let u_ring2g = Uniforms { model_matrix: mm_ring2_glow, ..u_ring2 };
            render_planet_add(framebuffer, &u_ring2g, &self.ring_arrays, PlanetShader::RingGoldGlow, true);

            let u_gas_gold = Uniforms { model_matrix: mm_gas_gold, view_matrix: view, proj_matrix: proj, screen_size, light_dir: gas_gold_ld, base_color: Color::from_hex(0x000000), ambient: (ambient_for_planets*0.85).max(0.10), star_pos };
            render_planet(framebuffer, &u_gas_gold, &self.sphere_arrays, PlanetShader::GasGoldBase, false);
            render_planet_add(framebuffer, &u_gas_gold, &self.sphere_arrays, PlanetShader::GasGoldEddies, false);
            render_planet_add(framebuffer, &Uniforms{ ambient: if frozen { 0.0 } else { t_real }, ..u_gas_gold }, &self.sphere_arrays, PlanetShader::GasGoldHighClouds, true);
            render_planet_add(framebuffer, &u_gas_gold, &self.sphere_arrays, PlanetShader::GasGoldAurora, true);
        }

        // ===== TRAILS (only in All) =====
        if matches!(self.inspect, Inspect::All) {
            if rocky_visible    { self.draw_trail(framebuffer, &view, &proj, screen_size, &self.rocky_trail,    0x44AAFF); }
            if gas_visible      { self.draw_trail(framebuffer, &view, &proj, screen_size, &self.gas_trail,      0xFFAA44); }
            if lava_visible     { self.draw_trail(framebuffer, &view, &proj, screen_size, &self.lava_trail,     0xFF5A22); }
            if verdant_visible  { self.draw_trail(framebuffer, &view, &proj, screen_size, &self.verdant_trail,  0x4CFF7A); }
            if gas_gold_visible { self.draw_trail(framebuffer, &view, &proj, screen_size, &self.gas_gold_trail, 0xE8B84A); }
        }

        // === Player spaceship (third-person, follows camera) ===
        if !self.warp_active {
            // Choose a focal target: use current inspection target's center to align ship
            let current_target = match self.inspect {
                Inspect::All | Inspect::Star => Vec3::new(0.0,0.0,0.0),
                Inspect::Rocky   => self.center_on_circle(self.rocky_orbit,                             self.rocky_orbit_speed * t_orbit),
                Inspect::Gas     => self.center_on_circle(self.rocky_orbit + self.gas_orbit_rel,        self.gas_orbit_speed * t_orbit),
                Inspect::Lava    => self.center_on_circle(self.rocky_orbit + self.lava_orbit_rel,       self.lava_orbit_speed * t_orbit),
                Inspect::Verdant => self.center_on_circle(self.rocky_orbit + self.verdant_orbit_rel,    self.verdant_orbit_speed * t_orbit),
                Inspect::GasGold => self.center_on_circle(self.rocky_orbit + self.gas_gold_orbit_rel,   self.gas_gold_orbit_speed * t_orbit),
            };
            let eye = self.camera.eye(current_target);

            // Basis vectors (robust: protect against zero-length)
            let mut forward = current_target - eye;
            if glm::length(&forward) < 1e-5 {
                forward = Vec3::new(0.0, 0.0, -1.0);
            }
            forward = glm::normalize(&forward);
            let world_up = Vec3::new(0.0, 1.0, 0.0);
            let right = glm::normalize(&glm::cross(&forward, &world_up));
            let up = glm::normalize(&glm::cross(&right, &forward));

            // Keep the ship at a constant camera-relative offset regardless of zoom
            let base_forward_dist = 420.0;
            let base_up_offset    = 140.0;
            let mut desired_ship = eye + forward * base_forward_dist - up * base_up_offset;

            // Obstacles: use ring outer radius for the gold gas giant to avoid its ring collision
            let ring2_outer = self.gas_gold_scale * 1.35 * 1.05; // matches RingGold glow scale
            let obstacles: [(Vec3, f32); 6] = [
                (Vec3::new(0.0, 0.0, 0.0), self.star_scale * 1.32 + 12.0),           // star + corona margin
                (rocky_center,   self.rocky_scale   * 1.05 + 12.0),
                (lava_center,    self.lava_scale    * 1.05 + 12.0),
                (verdant_center, self.verdant_scale * 1.05 + 12.0),
                (gas_center,     self.gas_scale     * 1.08 + 16.0),                   // sphere + small ring guard
                (gas_gold_center, ring2_outer + 18.0),                                // ring outer + margin
            ];

            // Iterative resolution: if colliding, increase camera distance so ship moves out with it.
            // This keeps formation and avoids NaNs/overlaps when planets drift into the ship.
            let mut cam_dist = self.camera.distance();
            let mut ship_pos = desired_ship;

            // Helper to test penetration of ship_pos against all obstacles
            let mut penetration = |p: Vec3| -> f32 {
                let mut max_pen = 0.0f32;
                for (center, radius) in &obstacles {
                    let d = glm::distance(&p, center);
                    if d.is_finite() {
                        let pen = radius - d;
                        if pen > max_pen { max_pen = pen; }
                    }
                }
                max_pen
            };

            // Resolve up to a few steps; each time we push camera outward and recompute formation
            for _ in 0..6 {
                let pen = penetration(ship_pos);
                if pen <= 0.0 { break; }
                cam_dist += pen + 10.0;                 // small safety margin
                self.camera.set_distance(cam_dist);
                let new_eye = self.camera.eye(current_target);
                ship_pos = new_eye + forward * base_forward_dist - up * base_up_offset;
            }

            // Final clamp fallback: if still numerically problematic, nudge along -forward slightly
            if !ship_pos.x.is_finite() || !ship_pos.y.is_finite() || !ship_pos.z.is_finite() {
                ship_pos = (eye + forward * (base_forward_dist + 20.0)) - up * base_up_offset;
            }

            // Orient the ship to face along camera forward, then rotate 180° around Y so the nose faces the camera.
            // Flip vertically (X + PI) and horizontally (Y + PI); no extra roll
            let (cyaw, cpitch) = self.camera.angles();
            let ship_rot = Vec3::new(cpitch + std::f32::consts::PI, cyaw + std::f32::consts::PI, 0.0);

            // Model matrix & uniforms
            let mm_ship = create_model_matrix(ship_pos, self.spaceship_scale, ship_rot);
            let hull_color = Color::from_hex(0x2E3A58); // Deep navy
            let edge_color = Color::from_hex(0x1A2030); // Copper-ish dark for panel lines
            let u_ship = Uniforms {
                model_matrix: mm_ship,
                view_matrix: view,
                proj_matrix: proj,
                screen_size,
                light_dir: forward,        // not used by unlit fill
                base_color: hull_color,
                ambient: 0.0,
                star_pos: Vec3::new(0.0,0.0,0.0),
            };

            // === Transform vertices once ===
            let transformed: Vec<_> = self.spaceship_arrays
                .par_iter()
                .map(|v| shaders::vertex_shader(v, &u_ship))
                .collect();

            // Assemble triangles
            let tris: Vec<_> = transformed
                .chunks_exact(3)
                .map(|c| [c[0].clone(), c[1].clone(), c[2].clone()])
                .collect();

            // Fill (flat/unlit) so the hull is solid
            let frags_fill: Vec<_> = tris
                .par_iter()
                .flat_map(|tri| triangle::triangle(
                    &tri[0], &tri[1], &tri[2],
                    u_ship.light_dir,
                    hull_color,
                    u_ship.ambient,
                ))
                .collect();
            for f in frags_fill {
                let x = f.position.x as isize; let y = f.position.y as isize;
                if x >= 0 && y >= 0 && (x as usize) < framebuffer.width && (y as usize) < framebuffer.height {
                    framebuffer.plot(x as usize, y as usize, f.color.to_hex(), f.depth);
                }
            }

            // Edge overlay (depth-tested panel lines) — draw three edges per triangle with interpolated depth
            for tri in &tris {
                let a = &tri[0].transformed_position;
                let b = &tri[1].transformed_position;
                let c = &tri[2].transformed_position;

                let col = edge_color.to_hex();
                draw_edge_screen_depth(
                    framebuffer,
                    a.x, a.y, a.z,
                    b.x, b.y, b.z,
                    col
                );
                draw_edge_screen_depth(
                    framebuffer,
                    b.x, b.y, b.z,
                    c.x, c.y, c.z,
                    col
                );
                draw_edge_screen_depth(
                    framebuffer,
                    c.x, c.y, c.z,
                    a.x, a.y, a.z,
                    col
                );
            }
        }
    }

        /// Push the ship back along forward if it intrudes any obstacle sphere.
    fn avoid_collisions(&self, desired: Vec3, forward: Vec3, obstacles: &[(Vec3, f32)]) -> Vec3 {
        let mut pos = desired;
        let mut fwd = forward;
        if glm::length(&fwd) < 1e-5 {
            fwd = Vec3::new(0.0, 0.0, -1.0);
        }
        fwd = glm::normalize(&fwd);

        for (center, radius) in obstacles {
            let to_c = pos - *center;
            let d = glm::length(&to_c);
            let min_d = *radius;
            if d.is_finite() && d < min_d {
                // push outward along -forward so the ship remains camera-front
                let push = (min_d - d) + 1.0;
                pos += -fwd * push;
            }
        }
        pos
    }

    fn draw_trail(&self, fb: &mut Framebuffer, view: &Mat4, proj: &Mat4, screen: (f32,f32), pts: &Vec<Vec3>, color: u32) {
        if pts.len() < 2 { return; }
        const TRAIL_DEPTH: f32 = 0.999_999;
        let projected: Vec<Option<(isize,isize)>> = pts.par_iter().map(|wp| project_to_screen(view, proj, screen, *wp)).collect();
        let mut last: Option<(isize, isize)> = None;
        for pix_opt in projected {
            if let Some(pix) = pix_opt {
                if let Some((px, py)) = last {
                    draw_line_2d_depth(fb, px, py, pix.0, pix.1, color, TRAIL_DEPTH);
                }
                last = Some(pix);
            } else { last = None; }
        }
    }

    fn draw_warp_overlay(&self, fb: &mut Framebuffer, mut progress: f32) {
        let (w, h) = (fb.width as isize, fb.height as isize);
        if w <= 0 || h <= 0 { return; }
        progress = progress.clamp(0.0, 1.0);
        let (cx, cy) = ((w / 2) as isize, (h / 2) as isize);

        let streaks = 140usize;
        let max_len = ((w.min(h)) as f32 * (0.20 + 0.60 * progress)) as isize;

        // simple LCG
        let mut s = self.warp_seed;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s as f32) / (u32::MAX as f32)
        };

        let col_a = 0xA0C8FFu32;
        let col_b = 0xFFFFFFu32;

        for _ in 0..streaks {
            let ang = next() * std::f32::consts::TAU;
            let jitter = (next() - 0.5) * 12.0;
            let len = (max_len as f32 * (0.25 + 0.75 * next()) * (0.35 + 0.65 * progress)) as isize;
            let sx = cx + (ang.cos() * jitter) as isize;
            let sy = cy + (ang.sin() * jitter) as isize;
            let ex = sx + (ang.cos() * len as f32) as isize;
            let ey = sy + (ang.sin() * len as f32) as isize;

            let t = progress;
            let (ar, ag, ab) = (((col_a >> 16) & 0xFF) as u32, ((col_a >> 8) & 0xFF) as u32, (col_a & 0xFF) as u32);
            let (br, bg, bb) = (((col_b >> 16) & 0xFF) as u32, ((col_b >> 8) & 0xFF) as u32, (col_b & 0xFF) as u32);
            let mr = (ar as f32 + (br as f32 - ar as f32) * t) as u32;
            let mg = (ag as f32 + (bg as f32 - ag as f32) * t) as u32;
            let mb = (ab as f32 + (bb as f32 - ab as f32) * t) as u32;
            let col = (mr << 16) | (mg << 8) | mb;

            draw_line_2d_add_noz(fb, sx, sy, ex, ey, col);
        }

        if progress > 0.75 {
            let ring = ((w.min(h)) as f32 * (progress - 0.75) * 0.8) as isize;
            let steps = 360usize;
            for i in 0..steps {
                let ang = (i as f32) / (steps as f32) * std::f32::consts::TAU;
                let ex = cx + (ang.cos() * ring as f32) as isize;
                let ey = cy + (ang.sin() * ring as f32) as isize;
                draw_line_2d_add_noz(fb, cx, cy, ex, ey, 0xCCEEFF);
            }
        }
    }
}