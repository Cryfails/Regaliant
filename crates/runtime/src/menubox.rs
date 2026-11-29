//! The test menu's window (`testmenu`), shaped like the one in BBFSS (Dear ImGui): a title bar with
//! a close X, a status line, a tab bar, sections (a title with a line), rows (checkbox, combo,
//! button) each with a grey "(?)" for its tooltip, and a footer. The port's own colours are kept.
//! The layout and the hit test are pure (design units, 1 unit = 1 pixel at 1080 lines, scaled by
//! `scale`); the pixels are drawn here: rounded shapes by a small coverage rasteriser straight into
//! a DIB, then the text by GDI. The presenter (`gpu::vk::present`) blits the image; the window
//! thread hit-tests against the last layout the presenter placed (`testmenu::PLACED`).

use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::Graphics::Gdi::*;

/// Window width and the metrics of Dear ImGui's defaults at scale 1 (BBFSS's 18 px font).
pub const W: f32 = 640.0;
const FONT: f32 = 18.0;
const FRAME_H: f32 = 24.0;
const PAD: f32 = 8.0;
const SPACE_X: f32 = 8.0;
const SPACE_Y: f32 = 4.0;
const INNER: f32 = 4.0;
const ROUND_FRAME: f32 = 4.0;
const ROUND_WIN: f32 = 6.0;
const ROUND_TAB: f32 = 5.0;
const COMBO_W: f32 = 198.0;
const TITLE_H: f32 = 24.0;
const LINE_H: f32 = 18.0;
const ENTRY_H: f32 = 22.0;
/// A tooltip's wrap width (30 x the font size) and padding.
const TIP_WRAP: f32 = 540.0;
const TIP_PAD: f32 = 8.0;
const TIP_LINE: f32 = 20.0;
/// The most lines a tooltip holds (the image the presenter keeps is this big).
const TIP_LINES: usize = 4;

pub const SAVED_NOTE: &str = "Choices are saved to testmenu.txt";
pub const RESTART_LINE: &str = "Changes apply at the next start";

const BG: [u8; 3] = [11, 11, 13];
const BRONZE: [u8; 3] = [150, 134, 104];
const TITLE_BG: [u8; 3] = [48, 43, 35];
const TEXT: [u8; 3] = [226, 216, 194];
const SUB: [u8; 3] = [150, 144, 132];
const WARM: [u8; 3] = [236, 206, 140];
const FRAME: [u8; 3] = [24, 23, 26];
const FRAME_EDGE: [u8; 3] = [66, 61, 52];
const BTN: [u8; 3] = [48, 43, 35];
const BRIGHT: [u8; 3] = [236, 226, 200];
const INK: [u8; 3] = [12, 11, 10];

/// What a row is as a widget.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Widget {
    Check { on: bool },
    Combo { preview: String, choices: [&'static str; 2], current: Option<usize> },
    Button { label: String },
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RowView {
    pub section: &'static str,
    pub label: &'static str,
    pub widget: Widget,
    /// Grey words after the "(?)".
    pub note: String,
    /// The tooltip.
    pub hint: &'static str,
    pub disabled: bool,
}

/// A part of the window under the pointer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Hit {
    None,
    TitleBar,
    CloseX,
    /// The clickable part of row `.0` (a checkbox with its label, a combo's frame, a button).
    Item(usize),
    Help(usize),
    Label(usize),
    /// Entry `.0` of the open dropdown.
    Entry(usize),
    CloseButton,
    /// The window, on nothing in it.
    Panel,
    Outside,
}

/// Everything the window shows, and its interaction state. The window's position is not here (a
/// drag only moves the blit).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct View {
    pub title: String,
    pub status: String,
    pub tabs: Vec<&'static str>,
    pub rows: Vec<RowView>,
    /// A row waits for the next start: the footer says so.
    pub restart_note: bool,
    pub footer_hint: String,
    pub hover: Hit,
    pub held: Hit,
    /// The row with the nav outline (`rows.len()`: the Close button).
    pub nav: Option<usize>,
    /// The open dropdown: its row and the highlighted entry.
    pub popup: Option<(usize, usize)>,
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    fn new(x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect { x, y, w, h }
    }
    pub fn right(&self) -> f32 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    pub fn contains(&self, x: f32, y: f32) -> bool {
        self.w > 0.0 && self.h > 0.0 && x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }
    fn inflate(&self, d: f32) -> Rect {
        Rect::new(self.x - d, self.y - d, self.w + 2.0 * d, self.h + 2.0 * d)
    }
}

#[derive(Clone, Debug)]
pub struct RowLay {
    pub item: Rect,
    pub label: Rect,
    pub help: Rect,
    pub note_x: f32,
}

#[derive(Clone, Debug)]
pub struct Popup {
    pub rect: Rect,
    pub entries: [Rect; 2],
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub w: f32,
    pub h: f32,
    pub title: Rect,
    pub close: Rect,
    pub status: Rect,
    pub tabs: Vec<Rect>,
    pub tab_line_y: f32,
    /// A section's top and title.
    pub sections: Vec<(f32, &'static str)>,
    pub rows: Vec<RowLay>,
    pub sep_y: f32,
    pub restart_y: Option<f32>,
    pub close_btn: Rect,
    pub saved_y: f32,
    pub hint_y: f32,
    pub popup: Option<Popup>,
}

/// A text's width in design units (an estimate for Segoe UI at 18 px: the layout and the hit
/// test must not need a device context).
pub fn text_w(s: &str) -> f32 {
    // Measured once per text with GDI (Segoe UI at 100 px, scaled to 18), so labels are not cut
    // short; the estimate below only when no device context is available.
    static CACHE: std::sync::OnceLock<parking_lot::Mutex<std::collections::HashMap<String, f32>>> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(w) = cache.lock().get(s) {
        return *w;
    }
    let w = measure(s).unwrap_or_else(|| text_w_estimate(s));
    cache.lock().insert(s.to_string(), w);
    w
}

fn measure(s: &str) -> Option<f32> {
    if s.is_empty() {
        return Some(0.0);
    }
    let t: Vec<u16> = s.encode_utf16().collect();
    unsafe {
        let dc = CreateCompatibleDC(std::ptr::null_mut());
        if dc.is_null() {
            return None;
        }
        let font = make_font(100.0 / FONT);
        let old = SelectObject(dc, font as _);
        let mut sz = windows_sys::Win32::Foundation::SIZE { cx: 0, cy: 0 };
        let ok = GetTextExtentPoint32W(dc, t.as_ptr(), t.len() as i32, &mut sz) != 0;
        SelectObject(dc, old);
        DeleteObject(font as _);
        DeleteDC(dc);
        // (A little slack for antialiasing at small sizes.)
        ok.then(|| sz.cx as f32 * FONT / 100.0 + 2.0)
    }
}

fn text_w_estimate(s: &str) -> f32 {
    s.chars()
        .map(|c| match c {
            'i' | 'l' | '.' | ',' | '\'' | ':' | ';' | '!' | '|' | 'j' => 4.6,
            ' ' | '(' | ')' | 't' | 'f' | 'I' | 'r' | '-' | '/' => 6.0,
            'm' | 'w' | 'M' | 'W' => 14.0,
            c if c.is_ascii_uppercase() => 11.0,
            _ => 9.0,
        })
        .sum()
}

/// The window's rectangles for `v` (pure).
pub fn layout(v: &View) -> Layout {
    let mut y = TITLE_H + PAD;
    let status = Rect::new(PAD, y, W - 2.0 * PAD, LINE_H);
    y += LINE_H + SPACE_Y;
    let mut tabs = Vec::new();
    let mut x = PAD;
    for t in &v.tabs {
        let w = text_w(t) + 16.0;
        tabs.push(Rect::new(x, y, w, FRAME_H));
        x += w + INNER;
    }
    let tab_line_y = y + FRAME_H;
    y = tab_line_y + 1.0 + SPACE_Y;
    let mut sections = Vec::new();
    let mut rows = Vec::new();
    let mut last: Option<&str> = None;
    for row in &v.rows {
        if last != Some(row.section) {
            sections.push((y, row.section));
            y += FRAME_H + SPACE_Y;
            last = Some(row.section);
        }
        let lw = text_w(row.label);
        let (item, label, right) = match &row.widget {
            Widget::Check { .. } => {
                let item = Rect::new(PAD, y, FRAME_H + INNER + lw, FRAME_H);
                (item, Rect::new(PAD + FRAME_H + INNER, y, lw, FRAME_H), item.right())
            }
            Widget::Combo { .. } => {
                let label = Rect::new(PAD + COMBO_W + INNER, y, lw, FRAME_H);
                (Rect::new(PAD, y, COMBO_W, FRAME_H), label, label.right())
            }
            Widget::Button { label } => {
                let item = Rect::new(PAD, y, text_w(label) + 2.0 * PAD, FRAME_H);
                (item, Rect::default(), item.right())
            }
        };
        let help = Rect::new(right + SPACE_X, y, text_w("(?)"), FRAME_H);
        rows.push(RowLay { item, label, help, note_x: help.right() + SPACE_X });
        y += FRAME_H + SPACE_Y;
    }
    let sep_y = y;
    y += 1.0 + SPACE_Y;
    let restart_y = if v.restart_note {
        let r = y;
        y += LINE_H + SPACE_Y;
        Some(r)
    } else {
        None
    };
    let close_btn = Rect::new(PAD, y, (text_w("Close") + 2.0 * PAD).max(80.0), FRAME_H);
    y += FRAME_H + SPACE_Y;
    let saved_y = y;
    y += LINE_H + SPACE_Y;
    let hint_y = y;
    y += 2.0 * LINE_H;
    let h = y + PAD;
    let popup = v.popup.and_then(|(r, _)| {
        let frame = rows.get(r)?.item;
        if !matches!(v.rows.get(r)?.widget, Widget::Combo { .. }) {
            return None;
        }
        let dh = 2.0 * 4.0 + 2.0 * ENTRY_H;
        // (Under the frame, above it when there is no room.)
        let top = if frame.bottom() + dh > h - PAD { frame.y - dh } else { frame.bottom() };
        let rect = Rect::new(frame.x, top, COMBO_W, dh);
        let e = |i: usize| Rect::new(rect.x + 4.0, rect.y + 4.0 + i as f32 * ENTRY_H, rect.w - 8.0, ENTRY_H);
        Some(Popup { rect, entries: [e(0), e(1)] })
    });
    Layout { w: W, h, title: Rect::new(0.0, 0.0, W, TITLE_H), close: Rect::new(W - 4.0 - 18.0, 3.0, 18.0, 18.0), status, tabs, tab_line_y, sections, rows, sep_y, restart_y, close_btn, saved_y, hint_y, popup }
}

/// The part of the window at (`x`, `y`) in design units from its top left (pure). An open
/// dropdown is tested first.
pub fn hit(l: &Layout, x: f32, y: f32) -> Hit {
    if let Some(p) = &l.popup {
        for (i, e) in p.entries.iter().enumerate() {
            if e.contains(x, y) {
                return Hit::Entry(i);
            }
        }
        if p.rect.contains(x, y) {
            return Hit::Panel;
        }
    }
    if !Rect::new(0.0, 0.0, l.w, l.h).contains(x, y) {
        return Hit::Outside;
    }
    if l.close.contains(x, y) {
        return Hit::CloseX;
    }
    if l.title.contains(x, y) {
        return Hit::TitleBar;
    }
    for (i, r) in l.rows.iter().enumerate() {
        if r.item.contains(x, y) {
            return Hit::Item(i);
        }
        if r.help.contains(x, y) {
            return Hit::Help(i);
        }
        if r.label.contains(x, y) {
            return Hit::Label(i);
        }
    }
    if l.close_btn.contains(x, y) {
        return Hit::CloseButton;
    }
    Hit::Panel
}

/// Pixels per design unit for a picture `rw` x `rh`: 1 at 1080 lines, at least 0.75, and smaller
/// when the window would not fit.
pub fn scale(rw: u32, rh: u32, l: &Layout) -> f32 {
    let s = (rh as f32 / 1080.0).max(0.75);
    s.min((rh as f32 - 16.0) / l.h).min((rw as f32 - 16.0) / l.w).max(0.1)
}

pub fn panel_size(l: &Layout, s: f32) -> (u32, u32) {
    ((l.w * s).round().max(1.0) as u32, (l.h * s).round().max(1.0) as u32)
}

/// The window's corner radius in pixels.
pub fn corner_px(s: f32) -> u32 {
    (ROUND_WIN * s).round().max(1.0) as u32
}

/// The window's top left (design units from the picture's top left) kept so that 80 units of its
/// width and its whole title bar stay in a picture of `pic` design units.
pub fn clamp_pos(pos: (f32, f32), panel_w: f32, pic: (f32, f32)) -> (f32, f32) {
    let lo = 80.0 - panel_w;
    let hi = (pic.0 - 80.0).max(lo);
    let ylo = 0.0;
    let yhi = (pic.1 - TITLE_H).max(ylo);
    (pos.0.clamp(lo, hi), pos.1.clamp(ylo, yhi))
}

/// How far each of the first `r` rows of a corner of radius `r` is cut in.
fn corner_insets(r: u32) -> Vec<u32> {
    (0..r)
        .map(|i| {
            let dy = r as f32 - (i as f32 + 0.5);
            (r as f32 - ((r * r) as f32 - dy * dy).max(0.0).sqrt()).round() as u32
        })
        .collect()
}

/// Source and destination rectangles (x, y, w, h) that blit a `w` x `h` panel with rounded
/// corners (radius `r`) to `origin` in the destination, cut to `bounds` (x0, y0, x1, y1); the
/// panel is blitted 1:1, so each region is one run of rows with the same cut-in.
pub fn blit_list(w: u32, h: u32, r: u32, origin: (i32, i32), bounds: (i32, i32, i32, i32)) -> Vec<([u32; 4], [u32; 4])> {
    let r = r.min(h / 2).min(w / 2);
    let ins = corner_insets(r);
    // (first row, rows, inset)
    let mut runs: Vec<(u32, u32, u32)> = Vec::new();
    let mut push = |y: u32, inset: u32| match runs.last_mut() {
        Some(l) if l.2 == inset && l.0 + l.1 == y => l.1 += 1,
        _ => runs.push((y, 1, inset)),
    };
    for y in 0..h {
        let inset = if y < r {
            ins[y as usize]
        } else if y >= h - r {
            ins[(h - 1 - y) as usize]
        } else {
            0
        };
        push(y, inset);
    }
    let mut out = Vec::new();
    for (y0, n, inset) in runs {
        let (lx, lw) = (inset, w.saturating_sub(2 * inset));
        let (dx0, dy0) = (origin.0 + lx as i32, origin.1 + y0 as i32);
        let (x0, y0c) = (dx0.max(bounds.0), dy0.max(bounds.1));
        let (x1, y1) = ((dx0 + lw as i32).min(bounds.2), (dy0 + n as i32).min(bounds.3));
        if x1 <= x0 || y1 <= y0c {
            continue;
        }
        let (cw, ch) = ((x1 - x0) as u32, (y1 - y0c) as u32);
        out.push(([(x0 - origin.0) as u32, (y0c - origin.1) as u32, cw, ch], [x0 as u32, y0c as u32, cw, ch]));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Tooltip

/// A tooltip (`testmenu::float`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Float {
    pub text: String,
}

/// The tooltip's wrapped lines and its width in design units.
fn float_lines(text: &str) -> (Vec<String>, f32) {
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        let next = if cur.is_empty() { word.to_string() } else { format!("{cur} {word}") };
        if !cur.is_empty() && text_w(&next) > TIP_WRAP {
            lines.push(std::mem::take(&mut cur));
            cur = word.to_string();
        } else {
            cur = next;
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines.truncate(TIP_LINES);
    let w = lines.iter().map(|l| text_w(l)).fold(0.0, f32::max);
    (lines, w)
}

/// The tooltip's size in pixels.
pub fn float_size(f: &Float, s: f32) -> (u32, u32) {
    let (lines, w) = float_lines(&f.text);
    (((w + 2.0 * TIP_PAD) * s).ceil() as u32, ((lines.len() as f32 * TIP_LINE + 2.0 * TIP_PAD - 4.0) * s).ceil() as u32)
}

/// The image the presenter keeps for any tooltip (a fixed size: it is not remade as they change).
pub fn float_canvas(s: f32) -> (u32, u32) {
    (((TIP_WRAP + 2.0 * TIP_PAD + 16.0) * s).ceil() as u32, ((TIP_LINES as f32 * TIP_LINE + 2.0 * TIP_PAD) * s).ceil() as u32)
}

// ---------------------------------------------------------------------------------------------
// Rasteriser (BGRA, top-down)

struct Canvas<'a> {
    px: &'a mut [u8],
    w: i32,
    h: i32,
}

const TL: u8 = 1;
const TR: u8 = 2;
const BL: u8 = 4;
const BR: u8 = 8;
const ALL: u8 = 15;

/// Coverage of pixel (`x`, `y`) by the rectangle `x0..x1` x `y0..y1` with rounded corners of radius
/// `r` (only the corners in `corners`).
fn rr_cov(x: i32, y: i32, (x0, y0, x1, y1): (i32, i32, i32, i32), r: i32, corners: u8) -> f32 {
    if x < x0 || x >= x1 || y < y0 || y >= y1 {
        return 0.0;
    }
    let r = r.min((x1 - x0) / 2).min((y1 - y0) / 2);
    if r <= 0 {
        return 1.0;
    }
    let (left, right, top, bottom) = (x < x0 + r, x >= x1 - r, y < y0 + r, y >= y1 - r);
    if !(left || right) || !(top || bottom) {
        return 1.0;
    }
    let flag = match (top, left) {
        (true, true) => TL,
        (true, false) => TR,
        (false, true) => BL,
        (false, false) => BR,
    };
    if corners & flag == 0 {
        return 1.0;
    }
    let cx = if left { x0 + r } else { x1 - r } as f32;
    let cy = if top { y0 + r } else { y1 - r } as f32;
    let rr = (r * r) as f32;
    let mut n = 0;
    for j in 0..4 {
        for i in 0..4 {
            let (sx, sy) = (x as f32 + (i as f32 + 0.5) / 4.0 - cx, y as f32 + (j as f32 + 0.5) / 4.0 - cy);
            if sx * sx + sy * sy <= rr {
                n += 1;
            }
        }
    }
    n as f32 / 16.0
}

fn mix(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8;
    [m(a[0], b[0]), m(a[1], b[1]), m(a[2], b[2])]
}

impl Canvas<'_> {
    fn blend(&mut self, x: i32, y: i32, c: [u8; 3], a: f32) {
        if a <= 0.0 || x < 0 || y < 0 || x >= self.w || y >= self.h {
            return;
        }
        let i = ((y * self.w + x) * 4) as usize;
        if a >= 1.0 {
            self.px[i] = c[2];
            self.px[i + 1] = c[1];
            self.px[i + 2] = c[0];
        } else {
            let d = [self.px[i + 2], self.px[i + 1], self.px[i]];
            let m = mix(d, c, a);
            self.px[i] = m[2];
            self.px[i + 1] = m[1];
            self.px[i + 2] = m[0];
        }
        self.px[i + 3] = 255;
    }

    fn fill_rr(&mut self, b: (i32, i32, i32, i32), r: i32, corners: u8, c: [u8; 3]) {
        let (x0, y0, x1, y1) = b;
        let rc = r.min((x1 - x0) / 2).min((y1 - y0) / 2).max(0);
        for y in y0.max(0)..y1.min(self.h) {
            let corner_row = rc > 0 && (y < y0 + rc || y >= y1 - rc);
            for x in x0.max(0)..x1.min(self.w) {
                let a = if corner_row && (x < x0 + rc || x >= x1 - rc) { rr_cov(x, y, b, rc, corners) } else { 1.0 };
                self.blend(x, y, c, a);
            }
        }
    }

    /// The outline of a rounded rectangle, `t` pixels thick, inside `b`.
    fn stroke_rr(&mut self, b: (i32, i32, i32, i32), r: i32, corners: u8, t: i32, c: [u8; 3]) {
        let (x0, y0, x1, y1) = b;
        let t = t.max(1);
        let inner = (x0 + t, y0 + t, x1 - t, y1 - t);
        let ri = (r - t).max(0);
        let m = r.max(t);
        for y in y0.max(0)..y1.min(self.h) {
            if y >= y0 + m && y < y1 - m {
                for x in (x0..x0 + t).chain(x1 - t..x1) {
                    self.blend(x, y, c, 1.0);
                }
                continue;
            }
            for x in x0.max(0)..x1.min(self.w) {
                let a = rr_cov(x, y, b, r, corners) - rr_cov(x, y, inner, ri, corners);
                self.blend(x, y, c, a);
            }
        }
    }

    fn line(&mut self, (ax, ay): (f32, f32), (bx, by): (f32, f32), thick: f32, c: [u8; 3]) {
        let pad = thick / 2.0 + 1.0;
        let (x0, x1) = ((ax.min(bx) - pad).floor() as i32, (ax.max(bx) + pad).ceil() as i32);
        let (y0, y1) = ((ay.min(by) - pad).floor() as i32, (ay.max(by) + pad).ceil() as i32);
        let (dx, dy) = (bx - ax, by - ay);
        let len2 = (dx * dx + dy * dy).max(1e-6);
        for y in y0..y1 {
            for x in x0..x1 {
                let (px, py) = (x as f32 + 0.5 - ax, y as f32 + 0.5 - ay);
                let t = ((px * dx + py * dy) / len2).clamp(0.0, 1.0);
                let d = ((px - t * dx).powi(2) + (py - t * dy).powi(2)).sqrt();
                self.blend(x, y, c, (thick / 2.0 + 0.5 - d).clamp(0.0, 1.0));
            }
        }
    }

    fn tri(&mut self, p: [(f32, f32); 3], c: [u8; 3]) {
        let xs = p.iter().map(|q| q.0);
        let ys = p.iter().map(|q| q.1);
        let (x0, x1) = (xs.clone().fold(f32::MAX, f32::min).floor() as i32, xs.fold(f32::MIN, f32::max).ceil() as i32);
        let (y0, y1) = (ys.clone().fold(f32::MAX, f32::min).floor() as i32, ys.fold(f32::MIN, f32::max).ceil() as i32);
        let side = |a: (f32, f32), b: (f32, f32), q: (f32, f32)| (b.0 - a.0) * (q.1 - a.1) - (b.1 - a.1) * (q.0 - a.0);
        for y in y0..y1 {
            for x in x0..x1 {
                let mut n = 0;
                for j in 0..4 {
                    for i in 0..4 {
                        let q = (x as f32 + (i as f32 + 0.5) / 4.0, y as f32 + (j as f32 + 0.5) / 4.0);
                        let (s0, s1, s2) = (side(p[0], p[1], q), side(p[1], p[2], q), side(p[2], p[0], q));
                        if (s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0) || (s0 <= 0.0 && s1 <= 0.0 && s2 <= 0.0) {
                            n += 1;
                        }
                    }
                }
                self.blend(x, y, c, n as f32 / 16.0);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Drawing

/// The shapes of the window (`popup`: only the open dropdown's, drawn over the text).
fn shapes(cv: &mut Canvas, v: &View, l: &Layout, s: f32, popup: bool) {
    let p = |f: f32| (f * s).round() as i32;
    let bx = |r: &Rect| (p(r.x), p(r.y), p(r.right()), p(r.bottom()));
    let rf = p(ROUND_FRAME);
    let one = p(1.0).max(1);
    if popup {
        let Some(pp) = &l.popup else { return };
        let Some((row, hi)) = v.popup else { return };
        cv.fill_rr(bx(&pp.rect), rf, ALL, FRAME);
        cv.stroke_rr(bx(&pp.rect), rf, ALL, one, BRONZE);
        let cur = match v.rows.get(row).map(|r| &r.widget) {
            Some(Widget::Combo { current, .. }) => *current,
            _ => None,
        };
        for (i, e) in pp.entries.iter().enumerate() {
            if i == hi {
                cv.fill_rr(bx(e), rf, ALL, BRONZE);
            } else if cur == Some(i) {
                cv.fill_rr(bx(e), rf, ALL, BTN);
            }
        }
        return;
    }
    let (w, h) = (p(l.w), p(l.h));
    // The window: filled, its title bar, its edge.
    cv.fill_rr((0, 0, w, h), p(ROUND_WIN), ALL, BG);
    cv.fill_rr((one, one, w - one, p(TITLE_H)), p(ROUND_WIN) - one, TL | TR, TITLE_BG);
    cv.stroke_rr((0, 0, w, h), p(ROUND_WIN), ALL, one, BRONZE);
    // The close X.
    let cb = bx(&l.close);
    let (xhov, xdown) = (v.hover == Hit::CloseX, v.held == Hit::CloseX && v.hover == Hit::CloseX);
    if xhov {
        cv.fill_rr(cb, rf, ALL, if xdown { BTN } else { BRONZE });
    }
    let (cx, cy) = ((cb.0 + cb.2) as f32 / 2.0, (cb.1 + cb.3) as f32 / 2.0);
    let arm = FONT * 0.5 * 0.7071 * s - 1.0;
    let xc = if xhov && !xdown { INK } else { TEXT };
    cv.line((cx - arm, cy - arm), (cx + arm, cy + arm), 1.5 * s, xc);
    cv.line((cx - arm, cy + arm), (cx + arm, cy - arm), 1.5 * s, xc);
    // Tabs: filled, an overline, the bar line under them.
    for t in &l.tabs {
        let b = bx(t);
        cv.fill_rr(b, p(ROUND_TAB), TL | TR, TITLE_BG);
        cv.fill_rr((b.0 + p(ROUND_TAB), b.1, b.2 - p(ROUND_TAB), b.1 + one), 0, 0, WARM);
    }
    cv.fill_rr((p(PAD), p(l.tab_line_y), p(l.w - PAD), p(l.tab_line_y) + one), 0, 0, FRAME_EDGE);
    // Section titles with their lines.
    for (y, text) in &l.sections {
        let mid = p(*y + FRAME_H / 2.0);
        let th = p(3.0).max(1);
        let tx = 28.0 + text_w(text);
        cv.fill_rr((p(PAD), mid - th / 2, p(20.0), mid - th / 2 + th), 0, 0, FRAME_EDGE);
        cv.fill_rr((p(tx + SPACE_X), mid - th / 2, p(l.w - PAD), mid - th / 2 + th), 0, 0, FRAME_EDGE);
    }
    // Rows.
    for (i, (row, rl)) in v.rows.iter().zip(&l.rows).enumerate() {
        let dis = row.disabled;
        let col = |c: [u8; 3]| if dis { mix(c, BG, 0.4) } else { c };
        let hov = !dis && v.hover == Hit::Item(i);
        let down = hov && v.held == Hit::Item(i);
        let open_here = v.popup.is_some_and(|(r, _)| r == i);
        let frame_look = |b: (i32, i32, i32, i32), cv: &mut Canvas, corners: u8| {
            let (fill, edge) = if down { (BRONZE, BRONZE) } else if hov || open_here { (BTN, BRONZE) } else { (FRAME, FRAME_EDGE) };
            cv.fill_rr(b, rf, corners, col(fill));
            cv.stroke_rr(b, rf, corners, one, col(edge));
        };
        match &row.widget {
            Widget::Check { on } => {
                let b = bx(&Rect::new(rl.item.x, rl.item.y, FRAME_H, FRAME_H));
                frame_look(b, cv, ALL);
                if *on {
                    let (x, y, k) = (b.0 as f32, b.1 as f32, FRAME_H * s);
                    let c = col(if down { INK } else { WARM });
                    let (a0, a1, a2) = ((x + k * 0.22, y + k * 0.52), (x + k * 0.43, y + k * 0.72), (x + k * 0.78, y + k * 0.30));
                    cv.line(a0, a1, 2.2 * s, c);
                    cv.line(a1, a2, 2.2 * s, c);
                }
            }
            Widget::Combo { .. } => {
                let b = bx(&rl.item);
                frame_look(b, cv, ALL);
                let ab = (b.2 - p(FRAME_H), b.1, b.2, b.3);
                let lit = hov || open_here;
                cv.fill_rr(ab, rf, TR | BR, col(if down { BRIGHT } else if lit { BRONZE } else { BTN }));
                let (cx, cy, k) = ((ab.0 + ab.2) as f32 / 2.0, (ab.1 + ab.3) as f32 / 2.0, 5.0 * s);
                cv.tri([(cx - k, cy - k * 0.5), (cx + k, cy - k * 0.5), (cx, cy + k * 0.7)], col(if lit { INK } else { WARM }));
            }
            Widget::Button { .. } => {
                let b = bx(&rl.item);
                let (fill, edge) = if down { (BRIGHT, BRIGHT) } else if hov { (BRONZE, BRONZE) } else { (BTN, BRONZE) };
                cv.fill_rr(b, rf, ALL, col(fill));
                cv.stroke_rr(b, rf, ALL, one, col(edge));
            }
        }
        if v.nav == Some(i) {
            cv.stroke_rr(bx(&rl.item.inflate(2.0)), rf + p(2.0), ALL, p(2.0).max(1), col(BRIGHT));
        }
    }
    // Footer: the separator, the Close button.
    cv.fill_rr((p(PAD), p(l.sep_y), p(l.w - PAD), p(l.sep_y) + one), 0, 0, FRAME_EDGE);
    let b = bx(&l.close_btn);
    let (hov, down) = (v.hover == Hit::CloseButton, v.held == Hit::CloseButton && v.hover == Hit::CloseButton);
    let (fill, edge) = if down { (BRIGHT, BRIGHT) } else if hov { (BRONZE, BRONZE) } else { (BTN, BRONZE) };
    cv.fill_rr(b, rf, ALL, fill);
    cv.stroke_rr(b, rf, ALL, one, edge);
    if v.nav == Some(v.rows.len()) {
        cv.stroke_rr(bx(&l.close_btn.inflate(2.0)), rf + p(2.0), ALL, p(2.0).max(1), BRIGHT);
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

const fn rgb(c: [u8; 3]) -> u32 {
    c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16
}

unsafe fn make_font(s: f32) -> HFONT {
    let name = wide("Segoe UI");
    unsafe { CreateFontW(-((FONT * s).round() as i32), 0, 0, 0, 400, 0, 0, 0, DEFAULT_CHARSET as _, OUT_TT_PRECIS as _, CLIP_DEFAULT_PRECIS as _, ANTIALIASED_QUALITY as _, (VARIABLE_PITCH as u32 | FF_DONTCARE as u32) as _, name.as_ptr()) }
}

unsafe fn text(dc: HDC, s: &str, c: [u8; 3], r: (i32, i32, i32, i32), flags: DRAW_TEXT_FORMAT) {
    let mut t: Vec<u16> = s.encode_utf16().collect();
    if t.is_empty() || r.2 <= r.0 {
        return;
    }
    let mut rc = RECT { left: r.0, top: r.1, right: r.2, bottom: r.3 };
    unsafe {
        SetTextColor(dc, rgb(c));
        DrawTextW(dc, t.as_mut_ptr(), t.len() as i32, &mut rc, flags | DT_NOPREFIX | DT_SINGLELINE);
    }
}

/// The window's text (`popup`: only the open dropdown's).
unsafe fn texts(dc: HDC, v: &View, l: &Layout, s: f32, popup: bool) {
    let p = |f: f32| (f * s).round() as i32;
    let bx = |r: &Rect| (p(r.x), p(r.y), p(r.right()), p(r.bottom()));
    let vc = DT_VCENTER | DT_LEFT | DT_END_ELLIPSIS;
    unsafe {
        if popup {
            if let (Some(pp), Some((row, hi))) = (&l.popup, v.popup) {
                if let Some(Widget::Combo { choices, .. }) = v.rows.get(row).map(|r| &r.widget) {
                    for (i, e) in pp.entries.iter().enumerate() {
                        let b = bx(e);
                        text(dc, choices[i], if i == hi { INK } else { TEXT }, (b.0 + p(INNER), b.1, b.2, b.3), vc);
                    }
                }
            }
            return;
        }
        text(dc, &v.title, TEXT, (p(INNER), 0, p(l.close.x), p(TITLE_H)), vc);
        text(dc, &v.status, SUB, bx(&l.status), vc);
        for (t, r) in v.tabs.iter().zip(&l.tabs) {
            text(dc, t, TEXT, bx(r), DT_VCENTER | DT_CENTER);
        }
        for (y, t) in &l.sections {
            text(dc, t, TEXT, (p(28.0), p(*y), p(28.0 + text_w(t) + 8.0), p(*y + FRAME_H)), vc);
        }
        for (i, (row, rl)) in v.rows.iter().zip(&l.rows).enumerate() {
            let dis = row.disabled;
            let col = |c: [u8; 3]| if dis { mix(c, BG, 0.4) } else { c };
            let hov = !dis && v.hover == Hit::Item(i);
            let lit = hov || v.popup.is_some_and(|(r, _)| r == i);
            match &row.widget {
                Widget::Check { .. } => text(dc, row.label, col(TEXT), bx(&rl.label), vc),
                Widget::Combo { preview, .. } => {
                    let b = bx(&rl.item);
                    text(dc, preview, col(TEXT), (b.0 + p(INNER), b.1, b.2 - p(FRAME_H) - p(2.0), b.3), vc);
                    text(dc, row.label, col(TEXT), bx(&rl.label), vc);
                    let _ = lit;
                }
                Widget::Button { label } => {
                    let down = hov && v.held == Hit::Item(i);
                    text(dc, label, col(if hov || down { INK } else { TEXT }), bx(&rl.item), DT_VCENTER | DT_CENTER)
                }
            }
            text(dc, "(?)", col(SUB), bx(&rl.help), vc);
            if !row.note.is_empty() {
                text(dc, &row.note, col(SUB), (p(rl.note_x), p(rl.help.y), p(l.w - PAD), p(rl.help.bottom())), vc);
            }
        }
        if let Some(y) = l.restart_y {
            text(dc, RESTART_LINE, WARM, (p(PAD), p(y), p(l.w - PAD), p(y + LINE_H)), vc);
        }
        let hov = v.hover == Hit::CloseButton;
        text(dc, "Close", if hov { INK } else { TEXT }, bx(&l.close_btn), DT_VCENTER | DT_CENTER);
        text(dc, SAVED_NOTE, SUB, (p(PAD), p(l.saved_y), p(l.w - PAD), p(l.saved_y + LINE_H)), vc);
        for (i, line) in v.footer_hint.lines().take(2).enumerate() {
            let y = l.hint_y + i as f32 * LINE_H;
            text(dc, line, SUB, (p(PAD), p(y), p(l.w - PAD), p(y + LINE_H)), vc);
        }
    }
}

/// A `w` x `h` DIB drawn by `f` (the device context and the bits), as top-down BGRA with alpha 255.
fn with_dib(w: u32, h: u32, f: impl FnOnce(HDC, *mut u8)) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    unsafe {
        let dc = CreateCompatibleDC(std::ptr::null_mut());
        if dc.is_null() {
            return out;
        }
        let mut bmi: BITMAPINFO = std::mem::zeroed();
        bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = w as i32;
        bmi.bmiHeader.biHeight = -(h as i32);
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let bmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        if bmp.is_null() || bits.is_null() {
            DeleteDC(dc);
            return out;
        }
        let old = SelectObject(dc, bmp as _);
        SetBkMode(dc, TRANSPARENT as _);
        f(dc, bits as *mut u8);
        GdiFlush();
        out.copy_from_slice(std::slice::from_raw_parts(bits as *const u8, (w * h * 4) as usize));
        for q in out.chunks_exact_mut(4) {
            q[3] = 255;
        }
        SelectObject(dc, old);
        DeleteObject(bmp as _);
        DeleteDC(dc);
    }
    out
}

/// The window as top-down BGRA pixels (alpha 255) at scale `s`, with its size.
pub fn render(v: &View, s: f32) -> (Vec<u8>, u32, u32) {
    let l = layout(v);
    let (w, h) = panel_size(&l, s);
    let px = with_dib(w, h, |dc, bits| unsafe {
        let font = make_font(s);
        let old = SelectObject(dc, font as _);
        let slice = |bits: *mut u8| std::slice::from_raw_parts_mut(bits, (w * h * 4) as usize);
        shapes(&mut Canvas { px: slice(bits), w: w as i32, h: h as i32 }, v, &l, s, false);
        texts(dc, v, &l, s, false);
        if l.popup.is_some() {
            GdiFlush();
            shapes(&mut Canvas { px: slice(bits), w: w as i32, h: h as i32 }, v, &l, s, true);
            texts(dc, v, &l, s, true);
        }
        SelectObject(dc, old);
        DeleteObject(font as _);
    });
    (px, w, h)
}

/// A tooltip drawn at the top left of the presenter's fixed tooltip image (`float_canvas`).
pub fn render_float(f: &Float, s: f32) -> (Vec<u8>, u32, u32) {
    let (cw, ch) = float_canvas(s);
    let (fw, fh) = float_size(f, s);
    let (lines, _) = float_lines(&f.text);
    let px = with_dib(cw, ch, |dc, bits| unsafe {
        let font = make_font(s);
        let old = SelectObject(dc, font as _);
        let p = |v: f32| (v * s).round() as i32;
        let slice = std::slice::from_raw_parts_mut(bits, (cw * ch * 4) as usize);
        let mut cv = Canvas { px: slice, w: cw as i32, h: ch as i32 };
        let b = (0, 0, (fw as i32).min(cw as i32), (fh as i32).min(ch as i32));
        cv.fill_rr(b, p(ROUND_FRAME), ALL, FRAME);
        cv.stroke_rr(b, p(ROUND_FRAME), ALL, p(1.0).max(1), FRAME_EDGE);
        for (i, line) in lines.iter().enumerate() {
            let y = TIP_PAD - 2.0 + i as f32 * TIP_LINE;
            text(dc, line, TEXT, (p(TIP_PAD), p(y), b.2 - p(TIP_PAD) + p(8.0), p(y + TIP_LINE)), DT_VCENTER | DT_LEFT);
        }
        SelectObject(dc, old);
        DeleteObject(font as _);
    });
    (px, cw, ch)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(section: &'static str, label: &'static str, widget: Widget, note: &str) -> RowView {
        RowView { section, label, widget, note: note.into(), hint: "A hint", disabled: false }
    }

    fn sample(restart: bool, popup: Option<(usize, usize)>) -> View {
        let combo = |p: &str| Widget::Combo { preview: p.into(), choices: ["Full", "Measured"], current: Some(0) };
        View {
            title: "Test settings".into(),
            status: "The game is not paused".into(),
            tabs: vec!["Test settings"],
            rows: vec![
                row("A", "One", Widget::Check { on: true }, ""),
                row("A", "Two", Widget::Check { on: false }, "from flip 1800"),
                row("B", "Three", combo("Full"), ""),
                row("B", "Four", Widget::Check { on: true }, "Applies at next start"),
                row("C", "Five", combo("Measured"), "Applies at next start"),
                row("D", "Copy", Widget::Button { label: "Copy save for testing...".into() }, ""),
            ],
            restart_note: restart,
            footer_hint: "line one\nline two".into(),
            hover: Hit::None,
            held: Hit::None,
            nav: None,
            popup,
        }
    }

    fn all_rects(l: &Layout) -> Vec<Rect> {
        let mut v = vec![l.title, l.close, l.status, l.close_btn];
        v.extend(l.tabs.iter().copied());
        for r in &l.rows {
            v.extend([r.item, r.help]);
            if r.label.w > 0.0 {
                v.push(r.label);
            }
        }
        if let Some(p) = &l.popup {
            v.push(p.rect);
            v.extend(p.entries);
        }
        v
    }

    #[test]
    fn rects_lie_inside_the_window() {
        for popup in [None, Some((2, 0)), Some((4, 1))] {
            for restart in [false, true] {
                let l = layout(&sample(restart, popup));
                for r in all_rects(&l) {
                    assert!(r.x >= 0.0 && r.y >= 0.0 && r.right() <= l.w && r.bottom() <= l.h, "{r:?} in {}x{}", l.w, l.h);
                }
            }
        }
        // The window fits a small picture by shrinking, never by skipping.
        let l = layout(&sample(true, None));
        for (rw, rh) in [(1280, 720), (1920, 1080), (3840, 2160), (640, 360)] {
            let s = scale(rw, rh, &l);
            let (w, h) = panel_size(&l, s);
            assert!(w <= rw && h <= rh, "{rw}x{rh}: {w}x{h} at {s}");
        }
        assert!((scale(1920, 1080, &l) - 1.0).abs() < 1e-6 || l.h > 1064.0);
        assert!((scale(3840, 2160, &l) - 2.0).abs() < 1e-6);
        assert!((scale(1280, 720, &l) - 0.75).abs() < 1e-6);
    }

    #[test]
    fn items_do_not_overlap_and_hit_their_centre() {
        let v = sample(true, None);
        let l = layout(&v);
        let items: Vec<Rect> = l.rows.iter().map(|r| r.item).chain([l.close_btn]).collect();
        for (i, a) in items.iter().enumerate() {
            for b in &items[i + 1..] {
                assert!(a.right() <= b.x || b.right() <= a.x || a.bottom() <= b.y || b.bottom() <= a.y, "{a:?} overlaps {b:?}");
            }
        }
        for (i, r) in l.rows.iter().enumerate() {
            let c = |q: &Rect| (q.x + q.w / 2.0, q.y + q.h / 2.0);
            let (x, y) = c(&r.item);
            assert_eq!(hit(&l, x, y), Hit::Item(i));
            let (x, y) = c(&r.help);
            assert_eq!(hit(&l, x, y), Hit::Help(i));
            if r.label.w > 0.0 && matches!(v.rows[i].widget, Widget::Combo { .. }) {
                let (x, y) = c(&r.label);
                assert_eq!(hit(&l, x, y), Hit::Label(i));
            }
        }
        assert_eq!(hit(&l, l.close.x + 9.0, l.close.y + 9.0), Hit::CloseX);
        assert_eq!(hit(&l, 100.0, 5.0), Hit::TitleBar);
        assert_eq!(hit(&l, l.close_btn.x + 3.0, l.close_btn.y + 3.0), Hit::CloseButton);
        assert_eq!(hit(&l, l.w - 1.0, l.h - 1.0), Hit::Panel);
        assert_eq!(hit(&l, -1.0, 10.0), Hit::Outside);
        assert_eq!(hit(&l, 10.0, l.h + 1.0), Hit::Outside);
        // The window's edge is the edge: a point just inside it is the panel's.
        assert_eq!(hit(&l, l.w - 0.5, l.status.y), Hit::Panel);
    }

    #[test]
    fn dropdown_is_tested_first_and_fits() {
        let v = sample(false, Some((2, 0)));
        let l = layout(&v);
        let p = l.popup.as_ref().unwrap();
        assert_eq!(p.rect.y, l.rows[2].item.bottom());
        for (i, e) in p.entries.iter().enumerate() {
            assert_eq!(hit(&l, e.x + 5.0, e.y + 5.0), Hit::Entry(i));
        }
        // (Over the row below it, the dropdown wins; the frame itself is still the frame.)
        assert_eq!(hit(&l, p.rect.x + 1.0, p.rect.bottom() - 1.0), Hit::Panel);
        assert_eq!(hit(&l, l.rows[2].item.x + 3.0, l.rows[2].item.y + 3.0), Hit::Item(2));
        // A row too low for a dropdown below opens it above.
        let mut v = sample(false, Some((4, 0)));
        v.rows.truncate(5);
        let l = layout(&v);
        let p = l.popup.as_ref().unwrap();
        assert!(p.rect.bottom() <= l.rows[4].item.y + 0.001 || p.rect.y >= l.rows[4].item.bottom());
        // A popup on a checkbox row makes none.
        assert!(layout(&sample(false, Some((0, 0)))).popup.is_none());
    }

    #[test]
    fn drag_clamp() {
        let pic = (1920.0, 1080.0);
        assert_eq!(clamp_pos((40.0, 40.0), 640.0, pic), (40.0, 40.0));
        assert_eq!(clamp_pos((-900.0, -50.0), 640.0, pic), (-560.0, 0.0));
        assert_eq!(clamp_pos((5000.0, 5000.0), 640.0, pic), (1840.0, 1056.0));
    }

    #[test]
    fn blit_regions_stay_inside() {
        for (s, h) in [(0.75f32, 480u32), (1.0, 640), (2.0, 1276)] {
            let w = (640.0 * s) as u32;
            let r = corner_px(s);
            let origin = (40, 40);
            let bounds = (0, 0, 3840, 2160);
            let list = blit_list(w, h, r, origin, bounds);
            assert!(list.len() <= 25, "{} regions at {s}", list.len());
            let mut area = 0u64;
            for (src, dst) in &list {
                assert!(src[0] + src[2] <= w && src[1] + src[3] <= h);
                assert!(dst[0] as i32 >= bounds.0 && (dst[0] + dst[2]) as i32 <= bounds.2 && (dst[1] + dst[3]) as i32 <= bounds.3);
                assert_eq!((src[0] as i32 + origin.0, src[1] as i32 + origin.1), (dst[0] as i32, dst[1] as i32));
                area += src[2] as u64 * src[3] as u64;
            }
            let full = w as u64 * h as u64;
            assert!(area < full && area + 4 * (r as u64 * r as u64) >= full);
        }
        // Part of the window off the picture's left and top: cut to it, still 1:1.
        let list = blit_list(640, 480, 6, (-560, -10), (0, 0, 1920, 1080));
        assert!(!list.is_empty());
        for (src, dst) in &list {
            assert!(dst[0] + dst[2] <= 1920 && dst[1] + dst[3] <= 1080);
            assert_eq!((src[0] as i32 - 560, src[1] as i32 - 10), (dst[0] as i32, dst[1] as i32));
            assert!(src[0] + src[2] <= 640 && src[1] + src[3] <= 480);
        }
        assert!(blit_list(640, 480, 6, (5000, 0), (0, 0, 1920, 1080)).is_empty());
    }

    #[test]
    fn rounded_coverage() {
        let b = (0, 0, 40, 40);
        assert_eq!(rr_cov(20, 20, b, 6, ALL), 1.0);
        assert!(rr_cov(0, 0, b, 6, ALL) < 0.2);
        assert_eq!(rr_cov(0, 0, b, 6, BR), 1.0);
        assert_eq!(rr_cov(-1, 5, b, 6, ALL), 0.0);
        let mut px = vec![0u8; 40 * 40 * 4];
        let mut cv = Canvas { px: &mut px, w: 40, h: 40 };
        cv.fill_rr(b, 6, ALL, BG);
        assert_eq!(&px[(20 * 40 + 20) * 4..(20 * 40 + 20) * 4 + 3], &[13, 11, 11]);
        assert_eq!(px[3], 0);
    }

    #[test]
    fn gdi_render_smoke() {
        let v = sample(true, Some((2, 1)));
        let (px, w, h) = render(&v, 1.0);
        let l = layout(&v);
        assert_eq!((w, h), panel_size(&l, 1.0));
        assert_eq!(px.len(), (w * h * 4) as usize);
        assert!(px.chunks_exact(4).all(|q| q[3] == 255));
        // The middle of the title bar is its fill (the text is to the left).
        let i = ((12 * w + 400) * 4) as usize;
        assert_eq!(&px[i..i + 3], &[35, 43, 48]);
        let f = Float { text: "A long hint that goes on and on and on and on and on and on and on and on and on and on and on".into() };
        let (fw, fh) = float_size(&f, 1.0);
        let (fp, cw, ch) = render_float(&f, 1.0);
        assert!(fw <= cw && fh <= ch);
        assert_eq!(fp.len(), (cw * ch * 4) as usize);
    }

    #[test]
    fn tooltip_wraps() {
        let (lines, w) = float_lines("short");
        assert_eq!((lines.len(), w > 0.0), (1, true));
        let long = "word ".repeat(40);
        let (lines, w) = float_lines(&long);
        assert!(lines.len() > 1 && lines.len() <= TIP_LINES && w <= TIP_WRAP);
    }

    #[test]
    fn long_text_is_measured_by_the_device_too() {
        // (The estimate and Segoe UI 18 px agree to within a quarter on a plain label.)
        let label = "Fallback draw while shaders compile";
        let real = unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            let font = make_font(1.0);
            let old = SelectObject(dc, font as _);
            let t: Vec<u16> = label.encode_utf16().collect();
            let mut sz = windows_sys::Win32::Foundation::SIZE { cx: 0, cy: 0 };
            GetTextExtentPoint32W(dc, t.as_ptr(), t.len() as i32, &mut sz);
            SelectObject(dc, old);
            DeleteObject(font as _);
            DeleteDC(dc);
            sz.cx as f32
        };
        let est = text_w(label);
        assert!(est > real * 0.75 && est < real * 1.25, "estimate {est}, device {real}");
    }
}
