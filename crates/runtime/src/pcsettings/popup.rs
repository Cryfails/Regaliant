//! The achievement pop-up, in the title's own HUD: a copy of its area-name caption (the frame
//! that names an area as the player enters it: its font, colours and layout) added to the
//! gauges' HUD scene (`hud`). It shows while `Setting_PC_TrophyPopup` is on (a copy of the
//! subtitles' condition on their setting, answered at the title's `UISetting_bool::Evaluate`)
//! and names the trophy through `Setting_PC_TrophyPopupName`, an int the title takes as a text
//! key's hash (as the caption takes the area's name), answered with the hash of the trophy's
//! name key (`PC_TROPHY_NAME_<id>`, in the title's text with the PC settings' lines). Each new
//! unlock shows for SHOW, one after another. Notices of the port's own (`note`: a PC setting
//! that could not take effect) show the same way, in gameplay only (no menu open).

use parking_lot::Mutex;
use std::time::{Duration, Instant};

pub const SETTING: &str = "Setting_PC_TrophyPopup";
pub const NAME_SETTING: &str = "Setting_PC_TrophyPopupName";
/// The caption's second line takes its text hash from an int setting too (its static key is
/// not used while a binding is set): answered with the hash of TITLE_KEY.
pub const TITLE_SETTING: &str = "Setting_PC_TrophyPopupTitle";
pub const TITLE_KEY: &str = "PC_TROPHY_POPUP_TITLE";
const SHOW: Duration = Duration::from_millis(6500);
const GAP: Duration = Duration::from_millis(800);

/// The text key naming trophy `id` in the pop-up.
pub fn name_key(id: u32) -> String {
    format!("PC_TROPHY_NAME_{id:02}")
}

/// The notices' text keys and texts (with the PC settings' lines): a small line saying what
/// could not take effect, a large one saying what the game does instead.
pub const NOTE_TEXTS: [(&str, &str); 6] = [
    ("PC_NOTE_DLSS", "DLSS COULD NOT RUN"),
    ("PC_NOTE_FSR", "FSR COULD NOT RUN"),
    ("PC_NOTE_XESS", "XESS COULD NOT RUN"),
    ("PC_NOTE_FG", "FRAME GENERATION COULD NOT RUN"),
    ("PC_NOTE_TAA", "The game's TAA is used"),
    ("PC_NOTE_FG_OFF", "It stays off for now"),
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Item {
    Trophy(u32),
    /// A notice: its small line's and its large line's text keys.
    Note(&'static str, &'static str),
}

struct State {
    queue: Vec<Item>,
    /// The item shown and since when.
    current: Option<(Item, Instant)>,
    /// The last one shown (its name stays while the caption fades out).
    last: Option<Item>,
    ended: Option<Instant>,
}

static STATE: Mutex<State> = Mutex::new(State { queue: Vec::new(), current: None, last: None, ended: None });

/// Notices given since the last tick (any thread).
static NOTES: Mutex<Vec<Item>> = Mutex::new(Vec::new());

/// A notice in the pop-up: `small` and `large` keys of `NOTE_TEXTS`, shown after those before it
/// once no menu is open.
pub fn note(small: &'static str, large: &'static str) {
    NOTES.lock().push(Item::Note(small, large));
}

/// Whether the pop-up shows now.
pub fn visible() -> bool {
    STATE.lock().current.is_some()
}

/// The hash of the shown item's large line's key (a trophy's name; 0: none yet).
pub fn name_hash() -> u32 {
    match STATE.lock().last {
        Some(Item::Trophy(id)) => super::cgpr::fnv1a(name_key(id).as_bytes()),
        Some(Item::Note(_, large)) => super::cgpr::fnv1a(large.as_bytes()),
        None => 0,
    }
}

/// The hash of the shown item's small line's key (a trophy's: TITLE_KEY).
pub fn title_hash() -> u32 {
    match STATE.lock().last {
        Some(Item::Note(small, _)) => super::cgpr::fnv1a(small.as_bytes()),
        _ => super::cgpr::fnv1a(TITLE_KEY.as_bytes()),
    }
}

/// Takes new unlocks and steps the pop-up (the vblank thread, each tick).
pub fn tick() {
    let news = crate::achievements::take_news();
    let notes = std::mem::take(&mut *NOTES.lock());
    let mut s = STATE.lock();
    s.queue.extend(news.into_iter().map(Item::Trophy));
    s.queue.extend(notes);
    let now = Instant::now();
    if let Some((_, since)) = s.current {
        if now.duration_since(since) >= SHOW {
            s.current = None;
            s.ended = Some(now);
        }
    }
    // (A notice waits while a menu is open: the caption is the HUD's, under the menu.)
    let waits = matches!(s.queue.first(), Some(Item::Note(..))) && crate::uistate::menu_depth().is_some_and(|d| d > 0);
    if s.current.is_none() && !s.queue.is_empty() && !waits && s.ended.is_none_or(|e| now.duration_since(e) >= GAP) {
        let item = s.queue.remove(0);
        match item {
            Item::Trophy(id) => crate::info!("achievements: pop-up for trophy {id}"),
            Item::Note(small, large) => crate::info!("pc settings: notice {small} / {large}"),
        }
        s.current = Some((item, now));
        s.last = Some(item);
    }
}
