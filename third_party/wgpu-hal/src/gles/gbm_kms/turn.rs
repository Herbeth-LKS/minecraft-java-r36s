//! Screens mounted sideways (`KMS_ROTATE`): handhelds whose panel is a portrait one in a
//! landscape case. The game draws to a texture the way the player looks at it, and each frame
//! ends with a draw that turns it onto the screen's image. Without a turn nothing here runs.
//!
//! `KMS_ROTATE` is how far clockwise the picture turns on the panel: `0`, `90`, `180`, `270`, or
//! `auto` for 90 on a panel taller than wide. winit's KMS backend reads the same variable, to
//! give the window the turned size.

use alloc::{format, string::String};
use glow::HasContext as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gles) enum Turn {
    None,
    Quarter,
    Half,
    ThreeQuarters,
}

impl Turn {
    /// What `KMS_ROTATE` asks for on a panel of `w` by `h`.
    pub(in crate::gles) fn wanted(w: u32, h: u32) -> Self {
        Self::parse(std::env::var("KMS_ROTATE").as_deref().unwrap_or(""), w, h)
    }

    fn parse(value: &str, w: u32, h: u32) -> Self {
        match value.trim() {
            "auto" if h > w => Self::Quarter,
            "90" => Self::Quarter,
            "180" => Self::Half,
            "270" => Self::ThreeQuarters,
            _ => Self::None,
        }
    }

    /// The panel's size for a picture's, and the other way round.
    pub(in crate::gles) fn size(self, w: u32, h: u32) -> (u32, u32) {
        match self {
            Self::None | Self::Half => (w, h),
            Self::Quarter | Self::ThreeQuarters => (h, w),
        }
    }

    /// The picture's pixel at the panel's `(x, y)`, for a picture of `w` by `h`; both have their
    /// first row at the top.
    pub(in crate::gles) fn source(self, x: usize, y: usize, w: usize, h: usize) -> (usize, usize) {
        match self {
            Self::None => (x, y),
            Self::Quarter => (y, h - 1 - x),
            Self::Half => (w - 1 - x, h - 1 - y),
            Self::ThreeQuarters => (w - 1 - y, x),
        }
    }

    /// `source` for a shader: the picture's `uv` from the panel's `p`, both 0 to 1.
    fn glsl(self) -> &'static str {
        match self {
            Self::None => "p",
            Self::Quarter => "vec2(p.y, 1.0 - p.x)",
            Self::Half => "vec2(1.0 - p.x, 1.0 - p.y)",
            Self::ThreeQuarters => "vec2(1.0 - p.y, p.x)",
        }
    }
}

/// The texture the game draws to and what turns it onto the screen.
#[derive(Debug)]
pub(in crate::gles) struct Turned {
    pub(in crate::gles) texture: glow::Texture,
    program: glow::Program,
    flip: Option<glow::UniformLocation>,
    vertex_array: glow::VertexArray,
    /// The panel's size.
    width: i32,
    height: i32,
}

impl Turned {
    /// For a picture of `width` by `height`. The GL context is current.
    pub(in crate::gles) fn new(
        gl: &glow::Context,
        turn: Turn,
        width: u32,
        height: u32,
        internal: u32,
        srgb: bool,
    ) -> Result<Self, String> {
        let (panel_w, panel_h) = turn.size(width, height);
        unsafe {
            let program = program(gl, turn, srgb)?;
            let flip = gl.get_uniform_location(program, "flip");
            let vertex_array = gl.create_vertex_array()?;
            let texture = gl.create_texture()?;
            let unit = gl.get_parameter_i32(glow::ACTIVE_TEXTURE) as u32;
            gl.active_texture(glow::TEXTURE0);
            let before = gl.get_parameter_texture(glow::TEXTURE_BINDING_2D);
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            gl.tex_storage_2d(glow::TEXTURE_2D, 1, internal, width as i32, height as i32);
            for (name, value) in [
                (glow::TEXTURE_MIN_FILTER, glow::NEAREST),
                (glow::TEXTURE_MAG_FILTER, glow::NEAREST),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, name, value as i32);
            }
            gl.bind_texture(glow::TEXTURE_2D, before);
            gl.active_texture(unit);
            Ok(Self {
                texture,
                program,
                flip,
                vertex_array,
                width: panel_w as i32,
                height: panel_h as i32,
            })
        }
    }

    /// Draws the picture turned over all of `target`: an image whose first row is the screen's
    /// top one, or the window's own framebuffer (`None`), whose first row is the bottom one.
    /// The state a pass does not set for itself is put back.
    pub(in crate::gles) fn draw(&self, gl: &glow::Context, target: Option<glow::Framebuffer>) {
        unsafe {
            let program = gl.get_parameter_program(glow::CURRENT_PROGRAM);
            let vertex_array = gl.get_parameter_vertex_array(glow::VERTEX_ARRAY_BINDING);
            let unit = gl.get_parameter_i32(glow::ACTIVE_TEXTURE) as u32;
            let mut viewport = [0; 4];
            gl.get_parameter_i32_slice(glow::VIEWPORT, &mut viewport);
            gl.active_texture(glow::TEXTURE0);
            let texture = gl.get_parameter_texture(glow::TEXTURE_BINDING_2D);
            let sampler = gl.get_parameter_sampler(glow::SAMPLER_BINDING);

            // The queue turns these off itself before each submission.
            for test in [
                glow::SCISSOR_TEST,
                glow::DEPTH_TEST,
                glow::STENCIL_TEST,
                glow::BLEND,
                glow::CULL_FACE,
                glow::POLYGON_OFFSET_FILL,
                glow::SAMPLE_ALPHA_TO_COVERAGE,
            ] {
                gl.disable(test);
            }
            gl.color_mask(true, true, true, true);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, target);
            // Every pixel is drawn: the GPU need not read back what the image held.
            let color = if target.is_some() {
                glow::COLOR_ATTACHMENT0
            } else {
                gl.draw_buffers(&[glow::BACK]);
                glow::COLOR
            };
            gl.invalidate_framebuffer(glow::DRAW_FRAMEBUFFER, &[color]);
            gl.viewport(0, 0, self.width, self.height);
            gl.bind_vertex_array(Some(self.vertex_array));
            gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            gl.bind_sampler(0, None);
            gl.use_program(Some(self.program));
            gl.uniform_1_f32(self.flip.as_ref(), if target.is_some() { 1.0 } else { -1.0 });
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            gl.use_program(program);
            gl.bind_sampler(0, sampler);
            gl.bind_texture(glow::TEXTURE_2D, texture);
            gl.active_texture(unit);
            gl.bind_vertex_array(vertex_array);
            gl.viewport(viewport[0], viewport[1], viewport[2], viewport[3]);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
        }
    }

    pub(in crate::gles) fn destroy(self, gl: &glow::Context) {
        unsafe {
            gl.delete_texture(self.texture);
            gl.delete_program(self.program);
            gl.delete_vertex_array(self.vertex_array);
        }
    }
}

unsafe fn program(gl: &glow::Context, turn: Turn, srgb: bool) -> Result<glow::Program, String> {
    let vertex = format!(
        "#version 300 es
precision highp float;
uniform float flip;
out highp vec2 uv;
void main() {{
  // One triangle over the whole screen.
  vec2 at = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(at, 0.0, 1.0);
  vec2 p = vec2(at.x, at.y * flip) * 0.5 + 0.5;
  uv = {};
}}",
        turn.glsl()
    );
    // A texture with an sRGB format is read as linear colours: back to what the screen takes.
    let encode = if srgb {
        "c.rgb = mix(12.92 * c.rgb, 1.055 * pow(c.rgb, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c.rgb));"
    } else {
        ""
    };
    let fragment = format!(
        "#version 300 es
precision mediump float;
in highp vec2 uv;
uniform sampler2D picture;
out vec4 color;
void main() {{
  vec4 c = texture(picture, uv);
  {encode}
  color = c;
}}"
    );
    unsafe {
        let program = gl.create_program()?;
        for (kind, source) in [
            (glow::VERTEX_SHADER, &vertex),
            (glow::FRAGMENT_SHADER, &fragment),
        ] {
            let shader = gl.create_shader(kind)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                gl.delete_program(program);
                return Err(format!("the shader that turns the picture: {log}"));
            }
            gl.attach_shader(program, shader);
            // Goes with the program.
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            return Err(format!("the program that turns the picture: {log}"));
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::Turn;

    #[test]
    fn auto_turns_only_a_portrait_panel() {
        assert_eq!(Turn::parse("auto", 720, 1280), Turn::Quarter);
        assert_eq!(Turn::parse("auto", 640, 480), Turn::None);
        assert_eq!(Turn::parse("auto", 720, 720), Turn::None);
        assert_eq!(Turn::parse("", 720, 1280), Turn::None);
        assert_eq!(Turn::parse("0", 720, 1280), Turn::None);
        assert_eq!(Turn::parse("270", 720, 1280), Turn::ThreeQuarters);
        assert_eq!(Turn::parse("180", 640, 480), Turn::Half);
        assert_eq!(Turn::parse("sideways", 720, 1280), Turn::None);
    }

    #[test]
    fn a_turn_moves_the_corners_clockwise() {
        // A picture of 4 by 3; the panel's corners show these pixels of it.
        assert_eq!(Turn::Quarter.size(4, 3), (3, 4));
        // The picture's top left goes to the panel's top right.
        assert_eq!(Turn::Quarter.source(2, 0, 4, 3), (0, 0));
        assert_eq!(Turn::Quarter.source(2, 3, 4, 3), (3, 0));
        assert_eq!(Turn::Quarter.source(0, 0, 4, 3), (0, 2));
        // To the bottom right, then to the bottom left.
        assert_eq!(Turn::Half.source(3, 2, 4, 3), (0, 0));
        assert_eq!(Turn::ThreeQuarters.source(0, 3, 4, 3), (0, 0));
        assert_eq!(Turn::ThreeQuarters.source(0, 0, 4, 3), (3, 0));
    }
}
