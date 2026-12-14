//! Patches of the title's own code (PPSA01341 01.007.000): stand-ins for
//! behavior this port does not reproduce yet, fixes of title bugs the port's
//! runs reach, adaptations to a shared PC (`jobidle`) and PC controls
//! (`camhook`). Each fix checks the original bytes first (another
//! title version is left alone and the mismatch logged), every applied fix is
//! logged, and `DS_TITLEFIX=0` turns them all off (to investigate the
//! underlying problem).

use crate::engine::ReadbackCallbacks;
use crate::gpu::native_frame::{
    diagnostic_host,
    resource::{HleCallback, Observation},
};
use crate::gpu::native_observe::{self as obs, group, visibility as vis};
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "temporal_view.rs"]
pub(crate) mod temporal_view;

type HookHandler = extern "sysv64" fn(*const u64, u32);

struct LegacyHook {
    handler: HookHandler,
    only_with: Option<&'static str>,
}

enum Change {
    /// Instructions that run before the ones `at` bytes into `from` (in a
    /// trampoline, `patch::Patcher::insert`), built at load time (they may
    /// name the fix's run counter).
    Insert { at: usize, code: fn(counter: u64) -> Vec<u8> },
    /// A production insert that also observes the displaced comparison on a test boot.
    ObserveDepth { at: usize },
    /// A single hook for the game's wait and the optional readback witnesses.
    Readback,
    /// A host function called with the registers before the instructions
    /// `at` bytes into `from` (`patch::Patcher::hook`).
    Hook { at: usize, handler: HookHandler },
    /// Read camera construction output while preserving the title's full vector state.
    TemporalView { handler: HookHandler },
    /// An observation handler with its own selection, typically @native_observe.
    /// A pre-existing hook keeps its original handler and predicate in legacy.
    Observe { at: usize, group: u32, handler: HookHandler, legacy: Option<LegacyHook> },
    /// The legacy callback gates its own observation and shares the decoded data.
    ObserveShared { at: usize, group: u32, handler: HookHandler, legacy: Option<LegacyHook> },
}

struct Fix {
    name: &'static str,
    /// Module-relative address of the instructions the fix expects in the main executable.
    offset: usize,
    /// Their length and FNV-1a hash (the game's own bytes are not kept in the port's source).
    from: (usize, u64),
    change: Change,
    kind: &'static str,
    why: &'static str,
    /// Applied only when one of these environment variables (`|`-separated) is set
    /// (diagnosis); `!NAME`: only when NAME is not set; `NAME=value`: only when
    /// NAME has that value.
    only_with: Option<&'static str>,
}

/// How many times each fix's inserted code ran (`status`; hooks keep their
/// own statistics).
static RUNS: [AtomicU64; FIXES.len()] = [const { AtomicU64::new(0) }; FIXES.len()];
/// Which fixes were applied.
static APPLIED: [std::sync::atomic::AtomicBool; FIXES.len()] = [const { std::sync::atomic::AtomicBool::new(false) }; FIXES.len()];

/// The stand-in used until 2026-10-11 (a byte patch) kept static meshes off
/// the GPU-driven batches (eboot+0xa21e77 `jne` -> `nop; jmp`), which drew
/// nothing here: the title's batch culling stores compare ballots, which the
/// shader translation now builds completely (STATUS: architecture).
const FIXES: &[Fix] = &[
    Fix {
        name: "collision mesh unload keeps a slot index",
        // BPCollisionMeshManager's unload (eboot+0xd51f0) moves components whose
        // collision body it releases back to the pending list
        // (`mov rcx,[rcx+28h]; cmp r12,[rbx+270h]`, rcx = the component) but
        // leaves their slot index (+0x33C) set. CollisionMeshBodyDestroy
        // (eboot+0xd4780) trusts that index: once the slot belongs to another
        // component, destroying this one releases the other's body and leaves
        // this one in the pending list, freed, for the next level's
        // loading-completed job to read (eboot+0xd4e16: World 8's levels
        // toured with three locations each, then the Nexus or 1-1; FINDINGS.md
        // 2026-10-19 night). The inserted code clears the index there, as the
        // destroy's own slot path does (eboot+0xd48f4).
        offset: 0xd5372,
        from: (11, 0xa66232c848f2b6bb),
        change: Change::Insert { at: 4, code: cmesh_unload_code },
        kind: "title bug",
        why: "components the collision mesh unload returns to the pending list lose their slot index",
        only_with: None,
    },
    // BPE's wait for work (eboot+0x83b640), where its scan of this worker's
    // job counters found nothing: `pause; mov r15,[rbx+r14*8+0E10h]`.
    Fix {
        name: "idle job workers sleep (wait)",
        offset: 0x83b6fd,
        from: (10, 0x6404c4c949f860c6),
        change: Change::Hook { at: 0, handler: crate::jobidle::wait_hook },
        kind: "shared-PC adaptation, `tune job_idle`",
        why: "the title's 13 job workers poll for work on 13 logical CPUs at all times",
        only_with: None,
    },
    // BPE's take (eboot+0x83b880), at the end of its pass over one queue
    // (`add r15,9220h`; the last queue's end is a take that found nothing).
    Fix {
        name: "idle job workers sleep (take)",
        offset: 0x83bf17,
        from: (7, 0x71e3819aac9c152e),
        change: Change::Hook { at: 0, handler: crate::jobidle::take_hook },
        kind: "shared-PC adaptation, `tune job_idle`",
        why: "jobs whose conditions do not hold yet are taken and put back by every worker without pause",
        only_with: None,
    },
    // The worker loop (eboot+0x83b520) running a job it took: `mov rdi,rbx;
    // mov rsi,r15` before the call.
    Fix {
        name: "idle job workers sleep (run)",
        offset: 0x83b570,
        from: (6, 0xe2b7f7c3f95da47a),
        change: Change::Hook { at: 0, handler: crate::jobidle::run_hook },
        kind: "shared-PC adaptation, `tune job_idle`",
        why: "a worker that runs a job is busy again",
        only_with: None,
    },
    // Raw mouse look (`camhook`, FINDINGS.md 2026-10-21 evening): the camera
    // stick reader (eboot+0x18bd60) after it loaded the stick into rdx: `mov
    // edi,[rbx+74h]; mov rsi,[rbx]` (rbx the camera's work context).
    Fix {
        name: "raw mouse look (stick)",
        offset: 0x18bd99,
        from: (6, 0x6b3b326505e11815),
        change: Change::Hook { at: 0, handler: crate::camhook::stick_hook },
        kind: "PC controls, `mouse_look_raw`",
        why: "mouse look through the right stick inherits the stick's response curve and top speed",
        only_with: None,
    },
    // ... and the end of the stage that adds the stick to the camera's pitch
    // and yaw (eboot+0x18cf00), which all of its paths reach: `mov
    // rax,[r15]; cmp rax,[rbp-20h]` (its stack guard check; rbx the context).
    Fix {
        name: "raw mouse look (angles)",
        offset: 0x18d1c4,
        from: (7, 0xd82de55227e30b5e),
        change: Change::Hook { at: 0, handler: crate::camhook::apply_hook },
        kind: "PC controls, `mouse_look_raw`",
        why: "the mouse turns the camera by its counts, not through the stick",
        only_with: None,
    },
    // ... and the bow's precision aim (`camhook::aim_hook`): after its stick stage stored the
    // aim's pitch and yaw (eboot+0x17692e), `vmovss xmm1,[rbx+9Ch]` (rbx the aim controller).
    Fix {
        name: "raw mouse look (bow aim)",
        offset: 0x176936,
        from: (8, 0xd74d122ae79883ef),
        change: Change::Hook { at: 0, handler: crate::camhook::aim_hook },
        kind: "PC controls, `mouse_look_raw`",
        why: "the mouse aims the bow by its counts, not through the stick",
        only_with: None,
    },
    // Diagnosis (`DS_CAMDEBUG=1`): the camera rig update's entry
    // (eboot+0x181b00: `push rbp; mov rbp,rsp; push r15`), rdi the rig: the
    // rigs seen, for the `cam` control command.
    Fix {
        name: "camera rigs (diagnosis)",
        offset: 0x181b00,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::camhook::rig_hook },
        kind: "diagnosis",
        why: "the `cam` command lists the camera rigs and their controllers",
        only_with: Some("DS_CAMDEBUG"),
    },
    // The virtual geometry scene (`vgdiag`): the per-frame update before the active entity
    // list is hashed into CreateScene's generation (`mov rdi,[rbp-0E8h]; mov r8d,811C9DC5h`,
    // the FNV-1a loop's start), where a held spawn enable goes back (and with `DS_VG_DIAG` the
    // list is logged) ...
    // The job threads' reads of the culled index counts (`cmp dword ptr [r10+rbx*4], 0`,
    // `cullread`): a read waits for the GPU work in flight that writes the counts, and a record
    // read non-zero in the last two flips is not dropped on a 0 read between the GPU's clear of
    // the counts and their refill (the intro's sky flashes, walls missing for a frame) ...
    Fix {
        name: "culling results read after the GPU's writes, held over their clear",
        offset: 0xad91de,
        from: (5, 0x0731273bf58b8b71),
        change: Change::ObserveDepth { at: 0 },
        kind: "title timing",
        why: "the CPU read the counts while the GPU's culling was still landing; a visible object then missed the depth pre-pass",
        only_with: Some("!DS_CULLREAD_DIAG"),
    },
    // ... or, with `DS_CULLREAD_DIAG`, a hook with the same hold and a log of the reads.
    Fix {
        name: "culling results read (diagnosis)",
        offset: 0xad91de,
        from: (5, 0x0731273bf58b8b71),
        change: Change::Hook { at: 0, handler: crate::cullread::read_hook },
        kind: "diagnosis",
        why: "logs what the title's CPU reads of its GPU culling results",
        only_with: Some("DS_CULLREAD_DIAG"),
    },
    // The title's CPU walks of its GPU frustum culling masks (`cullread`, the view masks): the
    // index culls per object set (eboot+0xa1f560, `cmp qword ptr [rdi+38h],0`), the culling reads
    // per set (eboot+0xa1f020, `push rbp; mov rbp,rsp; push r15`) and the draws per set
    // (eboot+0xa1f290, `push r14; push rbx; mov rax,rdi`) first wait for the GPU's writes of the
    // masks they walk ...
    Fix {
        name: "view masks walked after the GPU's writes (culls)",
        offset: 0xa1f560,
        from: (5, 0xa4d780dd637582e9),
        change: Change::Hook { at: 0, handler: crate::cullread::mask_wait_cull },
        kind: "title timing",
        why: "the culls walked the GPU's frustum culling masks while our GPU's writes were still landing; culls and draws then numbered objects differently",
        only_with: None,
    },
    Fix {
        name: "view masks walked after the GPU's writes (reads)",
        offset: 0xa1f020,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::cullread::mask_wait_read },
        kind: "title timing",
        why: "the culling reads walked the GPU's frustum culling masks before our GPU's writes landed",
        only_with: None,
    },
    Fix {
        name: "view masks walked after the GPU's writes (draws)",
        offset: 0xa1f290,
        from: (6, 0x7658a7ca3bc5a22c),
        change: Change::Hook { at: 0, handler: crate::cullread::mask_wait_draw },
        kind: "title timing",
        why: "the draws walked the GPU's frustum culling masks before our GPU's writes landed",
        only_with: None,
    },
    // ... and the static sections' decal draws (eboot+0xa20cae, `mov eax,[rdi+198h]`, past the
    // walk's early out) wait for the GPU's writes of the section's decal mask (`cullread::
    // decal_mask_wait`, 2026-11-20: the equipment menu's wall flicker).
    Fix {
        name: "decal masks walked after the GPU's writes",
        offset: 0xa20cae,
        from: (6, 0xa7d2d964b481f8b4),
        change: Change::Hook { at: 0, handler: crate::cullread::decal_mask_wait },
        kind: "title timing",
        why: "the static decals' draws walked the GPU's decal visibility mask before our GPU's writes landed; walls lost their decals for a frame",
        only_with: None,
    },
    // The shader preparation's self-play (`prepplay`): the levels' tour opens with a 120 s wait
    // of the title's automation; once the self-play sees the game in play that wait ends
    // (`prepplay::automation_wait_hook` at the automation's wait step, eboot+0xaf7bf0: `vmovss
    // xmm0,[rdi]; vsubss xmm0,xmm0,[rsi+8]`). Inert in any other session.
    Fix {
        name: "the self-play's opening wait ended once in play",
        offset: 0xaf7bf0,
        from: (9, 0xc4fca86b5b174336),
        change: Change::Hook { at: 0, handler: crate::prepplay::automation_wait_hook },
        kind: "self-play",
        why: "the levels' tour waited 120 s of the title's time from boot, ~148 s after the self-play had reached the game",
        only_with: None,
    },
    Fix {
        name: "VG spawning held after scene resets (per frame)",
        offset: 0xa553c7,
        from: (13, 0x9cb16a09a6dccd4c),
        change: Change::Hook { at: 0, handler: crate::vgdiag::list_hook },
        kind: "title timing",
        why: "a held spawn enable goes back once the scene has kept its numbering for a few frames",
        only_with: None,
    },
    // ... the reset of the scene's model numbering a new generation makes
    // (`mov eax,[rbp-131Ch]; mov byte ptr [r14+1],0`) ...
    Fix {
        name: "VG spawning held after scene resets (reset)",
        offset: 0xa656dc,
        from: (11, 0xeb41e0551ea737db),
        change: Change::Hook { at: 0, handler: crate::vgdiag::reset_hook },
        kind: "title timing",
        why: "plants spawned with a scene numbering a reset replaces a frame later keep the old model numbers (weeds drawn as tall grass out of the tutorial tunnel's walls)",
        only_with: None,
    },
    // ... and the spawn enable CreateScene stores (`mov [r15+1],al; mov rsi,[r15+0B0h]`),
    // held off for the frames after a reset.
    Fix {
        name: "VG spawning held after scene resets (enable)",
        offset: 0xa66b93,
        from: (11, 0xda3d353d8164bd25),
        change: Change::Hook { at: 0, handler: crate::vgdiag::enable_hook },
        kind: "title timing",
        why: "spawning waits until the scene's model numbering has held for a few frames",
        only_with: None,
    },
    // Diagnosis: the VG spawn grid's new centre stored (`vmovss [rdi+20h],xmm2; vmovss
    // [rdi+24h],xmm1`), the rebuild of the frame's spawn data marked after it.
    Fix {
        name: "VG spawn grid's centre changes logged",
        offset: 0xa5c37d,
        from: (10, 0xc67eedbe37e67377),
        change: Change::Hook { at: 0, handler: crate::vgdiag::cell_hook },
        kind: "diagnosis",
        why: "the spawn grid's centre cell changes, with the camera's position (DS_VG_DIAG)",
        only_with: Some("DS_VG_DIAG"),
    },
    // The VirtualGeometryRendering constructor after its budget stores (`mov r13,[r12+28h]`,
    // after `mov dword [r12+18h],24000h` and a call that reads only its locals).
    Fix {
        name: "VG instance pool raised",
        offset: 0xa54223,
        from: (5, 0x0b5567a3b0018a0b),
        change: Change::Hook { at: 0, handler: crate::vgdiag::pool_hook },
        kind: "title budget",
        why: "the views' plant capacities overran the 147,456-instance pool near a level view (the tutorial courtyard's leaves vanished in view as the camera tilted)",
        only_with: None,
    },
    // The TAA's per-view jitter (`jitter`): its function's entry, `mov rax,[rdi+68h]; cmp
    // dword ptr [rax+0AACh],0` (the forced index's test).
    Fix {
        name: "TAA jitter noted",
        offset: 0x9ed8d0,
        from: (11, 0x93065f1746a483d6),
        change: Change::Hook { at: 0, handler: crate::jitter::hook },
        kind: "PC settings: DLSS, FSR, XeSS",
        why: "the upscalers need each frame's jitter, which the title keeps in its projection",
        only_with: None,
    },
    // After the game stores the projection jitter at [rbx+0x80]. r14 is the render view.
    Fix {
        name: "temporal view projection and jitter",
        offset: 0x9edb53,
        from: (8, 0x895cac6aee99bc84),
        change: Change::TemporalView { handler: temporal_view::jittered_hook },
        kind: "PC upscaler input",
        why: "read the actual camera projection and projection jitter",
        only_with: Some("DS_TEMPORAL_VIEW=1"),
    },
    // This path explicitly writes zero to [rdx+0x80]. rsi is the render view.
    Fix {
        name: "temporal view projection without jitter",
        offset: 0x9edb80,
        from: (11, 0x3b0bb6a58fc45996),
        change: Change::TemporalView { handler: temporal_view::unjittered_hook },
        kind: "PC upscaler input",
        why: "record the camera whose projection jitter the title clears",
        only_with: Some("DS_TEMPORAL_VIEW=1"),
    },
    // The render resolution (`dispmode`, `DS_DISPLAY_MODE`): the per-frame
    // display mode choice (eboot+0x9fe6a3..), `test ecx,ecx; cmovne esi,ecx`
    // before `test eax,eax; cmovne esi,eax` (eax the options' mode).
    Fix {
        name: "display mode held (render resolution)",
        offset: 0x9fe6a8,
        from: (5, 0x64be9b4d9841022e),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_display },
        kind: "PC settings: Render Scale, `DS_DISPLAY_MODE`",
        why: "the title's render resolution follows its options (2560x1440 at the gate) and no PC setting",
        only_with: None,
    },
    // ... the same choice kept as the effective mode (eboot+0xb26030, +0xD28),
    // the same instructions ...
    Fix {
        name: "display mode held (effective mode)",
        offset: 0xb2606e,
        from: (5, 0x64be9b4d9841022e),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_rax },
        kind: "PC settings, `DS_DISPLAY_MODE`",
        why: "the effective mode follows the options",
        only_with: None,
    },
    // ... and the UI's 4K output test (eboot+0xde88c0): `test r15d,r15d; mov
    // rcx,[rdx]` before `cmovne eax,r15d` (r15d the options' mode).
    Fix {
        name: "display mode held (UI scale)",
        offset: 0xde88c0,
        from: (6, 0x009edbe6ece0abb9),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_r15 },
        kind: "PC settings, `DS_DISPLAY_MODE`",
        why: "the UI's scale follows the options' mode (4K for modes 3-5)",
        only_with: None,
    },
    // ... and the frame's copy of the settings (eboot+0xa4f2dd: memcpy of
    // 0xD8A bytes to r14+0x390), after it: `mov edx,1`.
    Fix {
        name: "display mode held (frame settings)",
        offset: 0xa4f2e9,
        from: (5, 0x5019e61086cedfec),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_snapshot },
        kind: "PC settings, `DS_DISPLAY_MODE`",
        why: "the frame's copy of the settings keeps the options' mode",
        only_with: None,
    },
    // The render size within a mode (`dispmode`, `DS_RENDER_SIZE`; and the
    // output size, `DS_OUTPUT_SIZE`): set display mode (eboot+0x90a600)
    // after it built the sizes for the render resolution manager: `lea
    // rdi,[rbx+0A8h]` before its call.
    Fix {
        name: "render size",
        offset: 0x90a6fc,
        from: (7, 0x1ff36c6035ccf317),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_render_size },
        kind: "PC settings, `DS_RENDER_SIZE`",
        why: "the title renders at its mode's size (2560x1440 at the gate) and no PC setting",
        only_with: None,
    },
    // The output size (`dispmode`: the Aspect Ratio setting, `DS_OUTPUT_SIZE`;
    // the hooks do nothing at the title's own size): the video-out
    // constructor's size block before its use, `mov rsi,r15; mov rdi,[rax]` ...
    Fix {
        name: "output size (constructor)",
        offset: 0x90b278,
        from: (6, 0x2247b521bcdead6b),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_ctor_sizes },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the title outputs 3840x2160 whatever the display",
        only_with: None,
    },
    // ... its two display targets, after `mov edi,0F00h; mov esi,870h`:
    // `mov edx,1` ...
    Fix {
        name: "output size (display target 0)",
        offset: 0x90af7e,
        from: (5, 0x5019e61086cedfec),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_targets },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the display targets are made at 3840x2160",
        only_with: None,
    },
    Fix {
        name: "output size (display target 1)",
        offset: 0x90b06b,
        from: (5, 0x5019e61086cedfec),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_targets },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the display targets are made at 3840x2160",
        only_with: None,
    },
    // ... the current mode's size getter (eboot+0x90ab90) before it stores
    // the output size: `mov [rsi+0Ch],rdx; mov [rsi+14h],r9d` ...
    Fix {
        name: "output size (size getter)",
        offset: 0x90ac57,
        from: (8, 0xe366030876dbf04d),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_size_getter },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the mode's sizes come from per-mode tables (the UI's target among their users)",
        only_with: None,
    },
    // ... and the UI's canvas before its layout (eboot+0xde8680): `lea
    // rsi,[rbp-30h]; mov rdi,rbx`.
    Fix {
        name: "output size (UI canvas)",
        offset: 0xde85db,
        from: (7, 0xa7e4cfea432e97d5),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_ui_canvas },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the UI is laid out on a 3840x2160 canvas in modes 3-5",
        only_with: None,
    },
    // The title menu's handler of a choice (eboot+0x7c9ae0): r12d the chosen item's hash, read
    // from the game values and compared with its items' from eboot+0x7c9d70, `cmp r12d,imm32`
    // (7 bytes; an unknown choice leaves the menu as it was). `quit::menu_hook` answers the
    // port's Exit Game item (`QuitGame`, `pcsettings::front_end`).
    Fix {
        name: "title menu Exit Game",
        offset: 0x7c9d70,
        from: (7, 0xd918dc0def1635c6),
        change: Change::Hook { at: 0, handler: crate::quit::menu_hook },
        kind: "Quit Game (the title menu's Exit Game)",
        why: "the port's Exit Game item on the title menu ends the session",
        only_with: None,
    },
    // The title's handler of a changed setting (eboot+0xb4700, an observer of
    // its settings registry; rsi the setting): `push rbp; mov rbp,rsp; push
    // rbx; push rax`. The PC settings learn every change there (`pcsettings`).
    Fix {
        name: "setting changes (PC settings)",
        offset: 0xb4700,
        from: (6, 0x83070935aae6d2c9),
        change: Change::Hook { at: 0, handler: crate::pcsettings::changed_hook },
        kind: "PC settings",
        why: "the port applies its settings when the title's SETTINGS screen changes them",
        only_with: None,
    },
    // The PC settings' values at the title's own settings paths (`pcsettings::store`): the
    // menu bindings' scans of the store (`UISetting_<type>::Evaluate`) for the PC keys ...
    // The button prompts (`pcsettings::prompts`): the text renderer's inline-image draw
    // (eboot+0x150e380) after its map from a text's button hash to a glyph entity's name hash
    // (r15d), before the entity's lookup: `lea rcx,[rbp-90h]`.
    // The menu pointer (`pcsettings::pointer`): the menu list's selection change
    // (UIBehaviorMenuList, eboot+0xe2a8d0: xmm0 the move's direction, rdi the list, esi an
    // item index used when the direction is zero, as the list's own focus handler calls it),
    // at its entry: `push rbp; mov rbp,rsp; push r15`.
    Fix {
        name: "menu pointer selects directly",
        offset: 0xe2a8d0,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::pcsettings::pointer::select_hook },
        kind: "PC controls",
        why: "the mouse pointer selects the item under it at once instead of stepping toward it",
        only_with: None,
    },
    // ... and the input grid's cell selection (UIBehaviorInputGrid, eboot+0xf648b0: rdi the
    // grid, esi the column, edx the row), at its entry: `push rbp; mov rbp,rsp; push r15`.
    Fix {
        name: "menu pointer selects grid cells directly",
        offset: 0xf648b0,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::pcsettings::pointer::grid_hook },
        kind: "PC controls",
        why: "the mouse pointer selects the grid cell under it at once instead of stepping toward it",
        only_with: None,
    },
    Fix {
        name: "button prompts (glyphs)",
        offset: 0x150e645,
        from: (7, 0x5852fe0d91453bd2),
        change: Change::Hook { at: 0, handler: crate::pcsettings::prompts::glyph_hook },
        kind: "PC controls",
        why: "the title's text shows PlayStation buttons only: keyboard, mouse and Xbox glyphs stand in for them",
        only_with: None,
    },
    Fix {
        name: "PC settings (bool lookups)",
        offset: 0xc3a8e5,
        from: (8, 0xc752abb0241b5555),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::eval_bool_hook },
        kind: "PC settings",
        why: "the achievement pop-up is shown by a setting the title's store does not hold",
        only_with: None,
    },
    Fix {
        name: "PC settings (int lookups)",
        offset: 0xc24245,
        from: (8, 0xd03f73fd5c6e9315),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::eval_int_hook },
        kind: "PC settings",
        why: "the title's store holds only the settings it registers",
        only_with: None,
    },
    Fix {
        name: "PC settings (float lookups)",
        offset: 0xc24d15,
        from: (7, 0x75b77c455c297c78),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::eval_float_hook },
        kind: "PC settings",
        why: "the title's store holds only the settings it registers",
        only_with: None,
    },
    // ... and the menu's setters (`mov qword ptr [rbp-48h],0` after each loads the store).
    Fix {
        name: "PC settings (int changes)",
        offset: 0xfa5cba,
        from: (8, 0x484e6b386f04fc65),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::set_int_hook },
        kind: "PC settings",
        why: "the port keeps and applies the PC settings the menu changes",
        only_with: None,
    },
    Fix {
        name: "PC settings (float changes)",
        offset: 0xfa5ee5,
        from: (8, 0x484e6b386f04fc65),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::set_float_hook },
        kind: "PC settings",
        why: "the port keeps and applies the PC settings the menu changes",
        only_with: None,
    },
    // The engine's frame allocator init (eboot+0x8114a0, `TaggedFrameAllocator`
    // with its arena: rdi, rsi): `mov byte ptr [rdi+8],1; lea rcx,[rdi+0C8h]`.
    Fix {
        name: "engine map (frame allocators)",
        offset: 0x8114a0,
        from: (11, 0x2e28f44da0de2f7b),
        change: Change::Hook { at: 0, handler: crate::engine::frame_alloc_hook },
        kind: "engine map (read only)",
        why: "the port learns the frame allocators and the GPU arena (front end 4)",
        only_with: None,
    },
    // The frame allocator's placement of an allocation (eboot+0x8121b2,
    // `lea rcx,[rax+r12+7]`: rax the start, r12 the size, r15 the allocator).
    Fix {
        name: "engine map (arena allocations)",
        offset: 0x8121b2,
        from: (5, 0x041cfc8b570b0201),
        change: Change::Insert { at: 0, code: crate::engine::alloc_insert_code },
        kind: "engine map (read only)",
        why: "the port records the GPU arena's allocations per MiB (front end 4's allocation table)",
        only_with: None,
    },
    // The arena's tag free with its lock held (eboot+0x7fe5d4,
    // `mov rax,[r8+728h]`: r8 the arena, r12 the tag).
    Fix {
        name: "engine map (arena tag frees)",
        offset: 0x7fe5d4,
        from: (7, 0x9ea495a12cbad53e),
        change: Change::Hook { at: 0, handler: crate::engine::arena_free_hook },
        kind: "engine map (read only)",
        why: "the port marks the GPU arena's freed units (front end 4's allocation table)",
        only_with: None,
    },
    // After the frame allocator placed an allocation (eboot+0x8121b7, `xor
    // edx,edx; and rcx,-8`: rax the start, r12 the size, r15 the allocator,
    // rbp its frame).
    Fix {
        name: "engine map (arena allocation census)",
        offset: 0x8121b7,
        from: (6, 0x9f059237e9db26e6),
        change: Change::Hook { at: 0, handler: crate::engine::alloc_census_hook },
        kind: "engine map (read only)",
        why: "the port counts the GPU arena's allocations by their call site (census)",
        only_with: Some("DS_ALLOC_CENSUS"),
    },
    // The title's texture streaming: CTexture::SetCurrentStreamingChunk after
    // its memcpy into the texture's memory (eboot+0x901465, `mov
    // [r14+0B8h],ebx`: r14 the texture, ebx the chunk index; the `je` at
    // eboot+0x9013c5 goes past it to eboot+0x90146c).
    Fix {
        name: "engine map (texture streaming)",
        offset: crate::gpu::native_observe::code::publication::TEX_CHUNK_SITE as usize,
        from: (7, 0xe317909174e15e3b),
        change: Change::ObserveShared {
            at: 0,
            group: group::RESOURCES,
            handler: crate::engine::tex_chunk_observe,
            legacy: Some(LegacyHook {
                handler: crate::engine::tex_chunk_hook,
                only_with: Some("DS_TEX_STREAM|@tex_chunk_mark"),
            }),
        },
        kind: "engine map (read only)",
        why: "the port learns when a streamed texture chunk's data is complete (census)",
        only_with: Some("@native_observe"),
    },
    // RAD's sound system: a voice's speaker-gain setter (eboot+0x1e4b340, `cmp edx,8; mov
    // ecx,8`: rdi the voice, rsi a speaker-by-channel gain matrix, edx the speaker count).
    // The title's movie player routes Bink track k to speaker k alone (eboot+0x981dec: a 5.1
    // movie as six mono tracks), so the one movie with sound, the PlayStation Studios logo
    // (one stereo track), played its left channel from the front left and lost its right.
    Fix {
        name: "stereo movie sound on both front speakers",
        offset: 0x1e4b340,
        from: (8, 0x3933a16e8590f353),
        change: Change::Hook { at: 0, handler: crate::hle::libs::devices::rad_speaker_hook },
        kind: "title bug",
        why: "a stereo movie track routed like a 5.1 movie's mono tracks keeps only its left channel",
        only_with: None,
    },
    // The heaps' allocate's one epilogue (eboot+0x802c2a, `mov rax,rbx; add
    // rsp,28h`, a branch target: rbx the block or 0, r12 the heap or the
    // heap + 0x20, [rbp-0x40] the size asked for, rbp its frame).
    Fix {
        name: "engine map (heap census)",
        offset: 0x802c2a,
        from: (7, 0xe655972d0f24a80f),
        change: Change::Hook { at: 0, handler: crate::engine::heap_census_hook },
        kind: "engine map (read only)",
        why: "the port counts the engine heaps' blocks by their call site (census)",
        only_with: Some("DS_HEAP_CENSUS"),
    },
    // The engine's readback helper's entry (eboot+0x909970, `xor eax,eax;
    // cmp dword ptr [rdi+1Ch],1Fh`: rdi the V#, esi the size, rdx the
    // destination, ecx the offset; the `je` after reads the cmp's flags).
    Fix {
        name: "engine readback of GPU output after its writers (live)",
        offset: 0x909970,
        from: (6, 0x46dff7a8af79963b),
        change: Change::Readback,
        kind: "live engine (CPU read rule)",
        why: "a CPU read of GPU output is answered only after the GPU work that writes it has run; output whose work did not run is a named stop",
        only_with: None,
    },
    // A static model section's hand-off of a mesh item to the GPU-driven batches
    // (eboot+0xa21e10) at its program check (`mov rax,[rbx+20h]; cmp dword ptr [rax+3D8h],4`,
    // then `jne` past the hand-off): `DS_CPU_DRAW_PATH=1` keeps every item on the title's CPU
    // draw path (the stand-in of 2026-10-10; it loses geometry: diagnosis only); with
    // `DS_CPUDRAW_CENSUS=1` the census of both paths (`cpudraw`; FINDINGS.md 2026-11-16).
    Fix {
        name: "static meshes on the CPU draw path",
        offset: 0xa21e6c,
        from: (11, 0xd65451942f7c6b6b),
        change: Change::Observe {
            at: 0,
            group: group::HISTORY,
            handler: crate::cpudraw::observe_handoff,
            legacy: Some(LegacyHook { handler: crate::cpudraw::handoff_hook, only_with: Some("DS_CPU_DRAW_PATH|DS_CPUDRAW_CENSUS") }),
        },
        kind: "rendering path (diagnosis)",
        why: "the census of the title's static mesh hand-off, or its items on the CPU draw path (DS_CPU_DRAW_PATH=1)",
        only_with: Some("@native_observe"),
    },
    // The same function's epilogue (`add rsp,68h; pop rbx`): `DS_CPU_DRAW_PATH` 3 and 4 give
    // an item it handed off to the CPU draw path too (`cpudraw::epilogue_hook`; 4 loses
    // geometry: diagnosis only).
    Fix {
        name: "static meshes on both draw paths",
        offset: 0xa222a8,
        from: (5, 0xf107f2dab9ac2fc1),
        change: Change::Observe {
            at: 0,
            group: group::HISTORY,
            handler: crate::cpudraw::observe_collector,
            legacy: Some(LegacyHook { handler: crate::cpudraw::epilogue_hook, only_with: Some("DS_CPU_DRAW_PATH") }),
        },
        kind: "rendering path (diagnosis)",
        why: "static mesh items the title hands to its GPU-driven batches are given to its CPU draw path too",
        only_with: Some("@native_observe"),
    },
    // The end of the Agc library's command-buffer init (eboot+0x1d0a4fb,
    // `mov dword ptr [rax+30h],0`: rax the buffer object, rsi its begin, rdx
    // its end; a leaf function without branches).
    Fix {
        name: "engine map (command buffers)",
        offset: 0x1d0a4fb,
        from: (7, 0xea3ec3f71d77b206),
        change: Change::Observe {
            at: 0,
            group: group::HISTORY,
            handler: crate::engine::observe_cb_init,
            legacy: Some(LegacyHook { handler: crate::engine::cb_init_hook, only_with: Some("DS_KCO") }),
        },
        kind: "engine map (read only)",
        why: "the port learns the command buffers' extents (the GPU arena's coherence census)",
        only_with: Some("@native_observe"),
    },
    // The CPU draw path's per-model adders (eboot+0xab4210 a chosen LOD's items, eboot+0xab4040
    // a model whole; both `push rbp; mov rbp,rsp; push r15`) and its loop over a pass's model
    // list (eboot+0xab4e7d, `mov rax,[r15+68h]; mov rdi,[r13]`): the census of `cpudraw`
    // (diagnosis; the hand-off's side is the hook above).
    Fix {
        name: "cpu draw census (LOD items)",
        offset: 0xab4210,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Observe {
            at: 0,
            group: group::UPPER,
            handler: crate::cpudraw::observe_lod,
            legacy: Some(LegacyHook { handler: crate::cpudraw::lod_hook, only_with: Some("DS_CPUDRAW_CENSUS") }),
        },
        kind: "diagnosis (read only)",
        why: "the port lists the models the CPU draw path walks by LOD",
        only_with: Some("@native_observe"),
    },
    Fix {
        name: "cpu draw census (items added)",
        offset: 0xabac10,
        from: (6, 0x82d75b35aabe3a5d),
        change: Change::Observe {
            at: 0,
            group: group::UPPER,
            handler: crate::cpudraw::observe_added,
            legacy: Some(LegacyHook { handler: crate::cpudraw::added_hook, only_with: Some("DS_CPUDRAW_CENSUS") }),
        },
        kind: "diagnosis (read only)",
        why: "the port lists the items the CPU draw path puts in its draw lists",
        only_with: Some("@native_observe"),
    },
    Fix {
        name: "cpu draw census (listed models)",
        offset: 0xab4e7d,
        from: (8, 0xf726edfbb3111c5b),
        change: Change::Observe {
            at: 0,
            group: group::UPPER,
            handler: crate::cpudraw::observe_listed,
            legacy: Some(LegacyHook { handler: crate::cpudraw::listed_hook, only_with: Some("DS_CPUDRAW_CENSUS") }),
        },
        kind: "diagnosis (read only)",
        why: "the port lists the models of the CPU draw path's per-pass lists",
        only_with: Some("@native_observe"),
    },
    Fix {
        name: "cpu draw census (whole models)",
        offset: 0xab4040,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Observe {
            at: 0,
            group: group::UPPER,
            handler: crate::cpudraw::observe_whole,
            legacy: Some(LegacyHook { handler: crate::cpudraw::whole_hook, only_with: Some("DS_CPUDRAW_CENSUS") }),
        },
        kind: "diagnosis (read only)",
        why: "the port lists the models the CPU draw path takes whole",
        only_with: Some("@native_observe"),
    },
    // A per-frame simulation stepped by 1/the display's refresh rate whatever the frame took
    // (eboot+0xe6f180: `vdivss xmm0,xmm0,[rax+28h]` at +0xe6f1f4, then `mov rax,[rbx+0F8h]`):
    // its step from the port (`gamestep::fixed_step_code`: the game's step, at most the
    // title's 1/59.94 s), so that it keeps its speed above 60 frames a second.
    Fix {
        name: "a per-frame simulation keeps its speed above 60 fps",
        offset: 0xe6f1f9,
        from: (7, 0x108842cc7285899d),
        change: Change::Insert { at: 0, code: crate::gamestep::fixed_step_code },
        kind: "PC frame rates, `tune pace_step`",
        why: "it steps by 1/59.94 s every frame, so twice as fast at 120 frames a second",
        only_with: None,
    },
    // Diagnosis (`DS_PACE_PAIR=1`): the render thread's submit of a frame with its flip
    // (CRenderContext::SubmitAndFlip, eboot+0x911d60: `push rbp; mov rbp,rsp; push r14`),
    // logged beside the frame steps to see what pairs a step with its flip; with
    // `DS_FLIGHTREC=1` the flight recorder's render-thread time (`gpu::flightrec`).
    Fix {
        name: "frame submits (diagnosis)",
        offset: 0x911d60,
        from: (6, 0x82d75b35aabe3a5d),
        change: Change::Observe {
            at: 0,
            group: group::UPPER,
            handler: crate::gamestep::observe_frame_submit,
            legacy: Some(LegacyHook { handler: crate::gamestep::submit_hook, only_with: Some("DS_PACE_PAIR|DS_FLIGHTREC") }),
        },
        kind: "diagnosis",
        why: "logs each frame's submit beside the frame steps",
        only_with: Some("@native_observe"),
    },
    // The frame step (`gamestep`): after the application's per-frame call of it returned
    // (eboot+0xb27f77 calls eboot+0xb280e0; `mov rax,[rbx+28E8h]`, rbx the application
    // object, its timer at +0x28F0).
    Fix {
        name: "the frame step follows the frames shown",
        offset: 0xb27f7c,
        from: (7, 0x6aae3b529a211d65),
        change: Change::Hook { at: 0, handler: crate::gamestep::after_step },
        kind: "PC frame rates, `tune pace_step`",
        why: "the title steps the game by 1/59.94 s at least and in halves of it, whatever the frames' real spacing",
        only_with: None,
    },
    // Starve classifier stamps (`jobidle::putback_hook`, installed only with
    // `DS_PROFILE_GUEST=3`): BPE's take puts back a job whose condition is false
    // (r13 the job): `or byte [r13+118h],10h`.
    Fix {
        name: "starve classifier: job put back",
        offset: 0x83bda0,
        from: (8, 0x687b6716302f4858),
        change: Change::Hook { at: 0, handler: crate::jobidle::putback_hook },
        kind: "diagnosis, `DS_PROFILE_GUEST=3`",
        why: "stamps when the job that ends a starved graphics wait was first seen and what it waits for",
        only_with: Some("DS_PROFILE_GUEST=3"),
    },
    // The take found every condition of a job true (r13), before the worker
    // mask test: `mov eax,[rbp-4Ch]; test [r13+128h],eax`.
    Fix {
        name: "starve classifier: job condition true",
        offset: 0x83bd40,
        from: (10, 0x12b7ba316dcecc2f),
        change: Change::Hook { at: 0, handler: crate::jobidle::true_hook },
        kind: "diagnosis, `DS_PROFILE_GUEST=3`",
        why: "stamps when the job that ends a starved graphics wait was first seen ready",
        only_with: Some("DS_PROFILE_GUEST=3"),
    },
    // The second condition test (eboot+0x83a600, rsi the job; called from the submit
    // 0x83a2db, the release 0x83b18f and the scan callback 0x83d6ef): jobs that pass leave
    // through 0x83bfce and never reach the hooks above.
    Fix {
        name: "starve classifier: second test entry",
        offset: 0x83a600,
        from: (7, 0x3694ec4bea73c8c6),
        change: Change::Hook { at: 0, handler: crate::jobidle::test_hook },
        kind: "diagnosis, `DS_PROFILE_GUEST=3`",
        why: "stamps a job the second condition test sees first",
        only_with: Some("DS_PROFILE_GUEST=3|DS_JOB_WAKE=1"),
    },
    // The scan callback after that test returned true: `mov rax,[rbx]; test [rax+128h],r12d`.
    Fix {
        name: "starve classifier: scan path true",
        offset: 0x83d6f8,
        from: (10, 0x86439bbc80d91c49),
        change: Change::Hook { at: 0, handler: crate::jobidle::scan_true_hook },
        kind: "diagnosis, `DS_PROFILE_GUEST=3`",
        why: "stamps when a job passed the second test in the scan",
        only_with: Some("DS_PROFILE_GUEST=3"),
    },
    // The release path after that test (`mov rax,[rbx+0AA0h]`; job at [rbp-38h]).
    Fix {
        name: "starve classifier: release path true",
        offset: 0x83b1c0,
        from: (7, 0xbb13d2f965b45737),
        change: Change::Hook { at: 0, handler: crate::jobidle::release_true_hook },
        kind: "diagnosis, `DS_PROFILE_GUEST=3`",
        why: "stamps when a job passed the second test in the release",
        only_with: Some("DS_PROFILE_GUEST=3"),
    },
    // The counter change (eboot+0x83ab40: rdi the system, rsi the counter, rdx the new
    // value; `push rbp; mov rbp,rsp; push r15`). 4 callers: 0x83b5cf (a job taken, +0x90
    // raised), 0x83c4c7 (a job ended, +0x98 lowered), 0x83c4e6 (+0xa0) and 0x83686d (the
    // global counter 0x2ee6ed0 += 10). It clears the waiters that match at system+0xf18
    // (match 0x83a9b0, clear 0x83aa75) and moves jobs whose conditions are all clear into
    // their queue's +0x85e0 list (0x83ad60-0x83adcf). About 30k calls a second: the handler
    // takes no lock and allocates nothing.
    Fix {
        name: "starve classifier: counter released",
        offset: 0x83ab40,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::jobidle::counter_hook },
        kind: "diagnosis, `DS_PROFILE_GUEST=3`",
        why: "stamps when a counter change releases the job that ends a starved graphics wait",
        only_with: Some("DS_PROFILE_GUEST=3"),
    },
];

/// Whether the fix of this name was applied.
/// FNV-1a (64-bit) of `b`: how a fix's expected instructions are recognized.
pub(crate) fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
}

pub fn applied(name: &str) -> bool {
    FIXES.iter().position(|f| f.name == name).is_some_and(|i| APPLIED[i].load(Ordering::Relaxed))
}

/// `mov dword ptr [rcx+33Ch], -1` after counting the run (rax kept; the
/// System V red zone below rsp skipped; the flags the counter changes are set
/// again by the displaced `cmp`).
fn cmesh_unload_code(counter: u64) -> Vec<u8> {
    let mut c = vec![0x48, 0x8d, 0x64, 0x24, 0x80, 0x50, 0x48, 0xb8]; // lea rsp,[rsp-80h]; push rax; mov rax, imm64
    c.extend_from_slice(&counter.to_le_bytes());
    c.extend_from_slice(&[0xf0, 0x48, 0xff, 0x00]); // lock inc qword ptr [rax]
    c.extend_from_slice(&[0x58, 0x48, 0x8d, 0xa4, 0x24, 0x80, 0x00, 0x00, 0x00]); // pop rax; lea rsp,[rsp+80h]
    c.extend_from_slice(&[0xc7, 0x81, 0x3c, 0x03, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff]); // mov dword ptr [rcx+33Ch], -1
    c
}

#[derive(Clone, Copy)]
pub(crate) struct NativeSite {
    pub rva: u64,
    pub expected_hash: u64,
    pub actual_hash: Option<u64>,
    pub checked_bytes: usize,
    pub installed: bool,
    pub legacy_selected: bool,
}

static NATIVE_SITES: std::sync::OnceLock<Vec<NativeSite>> = std::sync::OnceLock::new();

pub(crate) fn native_sites() -> Option<&'static [NativeSite]> {
    NATIVE_SITES.get().map(Vec::as_slice)
}

fn selected(predicate: Option<&str>) -> bool {
    predicate.is_none_or(|v| v.split('|').any(|n| match n.strip_prefix('!') {
        Some(x) => std::env::var_os(x).is_none(),
        None => match n.strip_prefix('@') {
            Some("native_observe") => crate::gpu::native_observe::boot_level() != 0,
            Some("tex_chunk_mark") => crate::gpu::tune::tex_chunk_mark() != 0,
            Some(_) => false,
            None => match n.split_once('=') {
                Some((k, value)) => std::env::var(k).ok().as_deref() == Some(value),
                None => std::env::var_os(n).is_some(),
            },
        },
    }))
}

fn native_site(p: &crate::patch::Patcher, f: &Fix, at: usize, legacy_selected: bool) -> NativeSite {
    NativeSite {
        rva: (f.offset + at) as u64,
        expected_hash: f.from.1,
        actual_hash: p.image.get(f.offset..f.offset + f.from.0).map(fnv1a),
        checked_bytes: f.from.0,
        installed: false,
        legacy_selected,
    }
}

// Used only when both handlers were selected at load. The original callback
// remains live at zero and gets the same saved register bank as before.
extern "sysv64" fn native_and_legacy(regs: *const u64, arg: u32) {
    if let Change::Observe { group, handler, legacy: Some(legacy), .. } = &FIXES[arg as usize].change {
        let active = if *group & (group::HISTORY | group::RESOURCES) != 0 {
            obs::history(*group)
        } else {
            obs::capture(*group)
        };
        dispatch_native_and_legacy(active, handler, &legacy.handler, regs, arg);
    }
}

extern "sysv64" fn cb_init_dispatch(regs: *const u64, flags: u32) {
    crate::engine::handover_cb_init(regs, 0);
    if flags & 1 != 0 && obs::history(group::HISTORY) {
        crate::engine::observe_cb_init(regs, 0);
    }
    if flags & 2 != 0 {
        crate::engine::cb_init_hook(regs, 0);
    }
}

fn dispatch_native_and_legacy(active: bool, native: &HookHandler, legacy: &HookHandler, regs: *const u64, arg: u32) {
    if active {
        native(regs, arg);
    }
    legacy(regs, arg);
}

#[cfg(test)]
mod observe_tests {
    use super::*;

    #[test]
    fn native_depth_wait_overrides_the_legacy_diagnostic() {
        assert_eq!(depth_fixes(true, false), (true, false));
        assert_eq!(depth_fixes(true, true), (true, false));
        assert_eq!(depth_fixes(false, false), (true, false));
        assert_eq!(depth_fixes(false, true), (false, true));
    }

    #[test]
    fn disabled_observer_does_not_suppress_the_legacy_callback() {
        static NATIVE: AtomicU64 = AtomicU64::new(0);
        static LEGACY: AtomicU64 = AtomicU64::new(0);
        extern "sysv64" fn native(_: *const u64, _: u32) { NATIVE.fetch_add(1, Ordering::Relaxed); }
        extern "sysv64" fn legacy(_: *const u64, _: u32) { LEGACY.fetch_add(1, Ordering::Relaxed); }
        dispatch_native_and_legacy(false, &(native as HookHandler), &(legacy as HookHandler), std::ptr::null(), 0);
        assert_eq!(NATIVE.load(Ordering::Relaxed), 0);
        assert_eq!(LEGACY.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn native_pass_title_fix_owns_the_last_arena_bytes() {
        use crate::patch::{GatedHandler, GatedHook, Patcher};

        extern "sysv64" fn handler(_: *const u64, _: u32) {}

        let mut image = [0x90; 32];
        let mut trampoline = [0; 256];
        let mut patcher = Patcher {
            image: &mut image, base: 0x1000, tls_slot_disp: 0, tramp_base: 0x2000,
            tramp: &mut trampoline, tramp_used: 0, hook_allocator: Some(0x2800), native_arena: None,
        };
        let ranges = [(0, 32)];
        let title = |p: &mut Patcher| {
            // The insertion, five displaced bytes and its jump fill the arena.
            p.insert(0, &ranges, &[0x90; 246]).unwrap();
            assert_eq!(p.arena_usage(), (256, 0));
            (1, 1)
        };
        let native = |p: &mut Patcher| {
            assert_eq!(p.image[0], 0xe9);
            let site = |rva| GatedHook {
                rva, len: 5, handler: GatedHandler::Registers(handler), arg: 0, gate: None, timing: None,
            };
            let failed = p.hook_group(&ranges, &[site(8), site(16)]).unwrap_err();
            assert_eq!(failed, (8, "trampoline space exhausted".into()));
            assert_eq!(&p.image[8..21], &[0x90; 13]);
            assert_eq!(p.arena_usage(), (256, 0));
        };
        install_title_then_native(&mut patcher, title, Some(native), 0);
    }


    #[test]
    fn native_pass_measures_the_title_arena_without_running_the_image() {
        let Some(path) = std::env::var_os("NPASS_ARENA_EBOOT") else { return; };
        const CHILD: &str = "NPASS_ARENA_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let (_, test) = concat!(module_path!(), "::native_pass_measures_the_title_arena_without_running_the_image")
                .split_once("::").unwrap();
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"]).env(CHILD, "1")
                .env("DS_NATIVE_PASS_HOOKS", "1").env("DS_NATIVE_PASS", "0")
                .env("DS_NATIVE_OBSERVE", "0").output().unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            for line in stderr.lines().filter(|line| line.contains("TITLEFIX expected=")
                || line.contains("NPASS ARENA ") || line.contains("NPASS RESERVE ")
                || line.contains("status=refused"))
            {
                println!("{line}");
            }
            assert!(result.status.success(), "{stderr}");
            assert!(stderr.lines().any(|line| line.contains("NPASS ARENA installed=")
                && line.contains(" refused=0 ")), "{stderr}");
            return;
        }
        let bytes = std::fs::read(path).unwrap();
        let bytes = if dsconfig::self_file::is_self(&bytes) {
            dsconfig::self_file::decrypted_elf(&bytes).unwrap()
        } else { bytes };
        let module = sce_elf::Module::parse(bytes).unwrap();
        let image_size = module.image_span(crate::mem::PAGE);
        let mut image = vec![0; image_size as usize];
        let mut frame = None;
        let mut code_end = 0;
        for (i, ph) in module.phdrs.iter().enumerate() {
            if matches!(ph.p_type, sce_elf::PT_LOAD | sce_elf::PT_SCE_RELRO) {
                if let Some(data) = module.segment_data(i) {
                    let at = ph.p_vaddr as usize;
                    image[at..at + data.len()].copy_from_slice(data);
                }
                if ph.p_flags & sce_elf::PF_X != 0 { code_end = ph.p_vaddr + ph.p_memsz; }
            } else if ph.p_type == sce_elf::PT_GNU_EH_FRAME {
                frame = Some(ph.p_vaddr);
            }
        }
        let base = crate::mem::MODULE_BASE;
        let view = crate::ehframe::Image { base, bytes: &image };
        let ranges = crate::ehframe::function_ranges(&view, frame.unwrap()).unwrap();
        let mut trampoline = vec![0; 0x40000];
        let mut p = crate::patch::Patcher {
            image: &mut image, base, tls_slot_disp: crate::patch::teb_tls_slot_offset(0),
            tramp_base: base + image_size, tramp: &mut trampoline,
            tramp_used: 0, hook_allocator: None, native_arena: None,
        };
        let mut stats = crate::patch::PatchStats::default();
        p.patch_functions(&ranges, &mut stats);
        crate::cpucheck::sse4a_rewrite(&mut p, &ranges, "arena fixture");
        p.patch_raw_fs_zero(code_end, &mut stats);
        let plan = prepare_native_pass(p.image_view(), false).unwrap();
        install_title_then_native(&mut p, |p| apply_title_fixes(p, &ranges, &FIXES, false, true, true),
            Some(|p: &mut crate::patch::Patcher| install_native_pass(p, &ranges, plan, true)), 0);
        assert_ne!(p.arena_usage().1, 0);
    }

    #[test]
    fn native_pass_title_fix_failure_preserves_the_table_count() {
        const CHILD: &str = "NPASS_TITLE_FIX_TABLE_TEST";
        if std::env::var_os(CHILD).is_some() {
            let mut image = [0x90; 24];
            let mut trampoline = [0; 256];
            let mut patcher = crate::patch::Patcher {
                image: &mut image, base: 0x1000, tls_slot_disp: 0, tramp_base: 0x2000,
                tramp: &mut trampoline, tramp_used: 0, hook_allocator: None, native_arena: None,
            };
            let valid = fnv1a(&[0x90; 5]);
            let table = [
                ("first", 0, valid), ("mismatched fixture", 8, 0), ("last", 16, valid),
            ].map(|(name, offset, hash)| Fix {
                name, offset, from: (5, hash),
                change: Change::Insert { at: 0, code: |_| Vec::new() },
                kind: "fixture", why: "fixture", only_with: None,
            });
            install_title_then_native(&mut patcher,
                |p| apply_title_fixes(p, &[(0, 24)], &table, false, false, false),
                None::<fn(&mut crate::patch::Patcher)>, 0);
            return;
        }
        let (_, test) = concat!(module_path!(), "::native_pass_title_fix_failure_preserves_the_table_count")
            .split_once("::").unwrap();
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"]).env(CHILD, "1").output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        assert!(stderr.contains("TITLEFIX expected=3 installed=2 rejected=1"), "{stderr}");
        assert!(stderr.contains("title fix 'mismatched fixture': unexpected bytes"), "{stderr}");
    }

    #[test]
    fn native_pass_rejected_plan_is_counted_on_both_lines() {
        const CHILD: &str = "NPASS_TITLE_REJECTED_PLAN_TEST";
        if std::env::var_os(CHILD).is_some() {
            let mut image = [0x90; 8];
            let mut trampoline = [0; 64];
            let mut patcher = crate::patch::Patcher {
                image: &mut image, base: 0x1000, tls_slot_disp: 0, tramp_base: 0x2000,
                tramp: &mut trampoline, tramp_used: 0, hook_allocator: None, native_arena: None,
            };
            install_title_then_native(&mut patcher, |_| (1, 1),
                Some(|_: &mut crate::patch::Patcher| {}), 1);
            return;
        }
        let (_, test) = concat!(module_path!(), "::native_pass_rejected_plan_is_counted_on_both_lines")
            .split_once("::").unwrap();
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"]).env(CHILD, "1").output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        assert!(stderr.contains("TITLEFIX expected=1 installed=1 rejected=1"), "{stderr}");
        assert!(stderr.contains("NPASS ARENA installed=0 refused=0 rejected=1"), "{stderr}");
    }

    #[test]
    fn native_pass_title_fix_failure_stops_only_prepared_boots() {
        use crate::patch::Patcher;

        const CHILD: &str = "NPASS_TITLE_FIX_FAILURE_TEST";
        const TEST: &str = concat!(module_path!(), "::native_pass_title_fix_failure_stops_only_prepared_boots");
        if std::env::var_os(CHILD).is_some() {
            let mut image = [0x90; 32];
            let mut trampoline = [0; 256];
            let mut patcher = Patcher {
                image: &mut image, base: 0x1000, tls_slot_disp: 0, tramp_base: 0x2000,
                tramp: &mut trampoline, tramp_used: 0, hook_allocator: None, native_arena: None,
            };
            let prepared = crate::gpu::native_pass::requested_at_boot();
            let strict = crate::gpu::native_pass::strict_hooks_at_boot();
            let (expected, installed) = apply_title_fixes(&mut patcher, &[], &FIXES, false, prepared, strict);
            assert!(expected > 0);
            assert_eq!(installed, 0);
            return;
        }

        // The libtest filter omits the binary crate's name.
        let (_, test) = TEST.split_once("::").unwrap();
        let exe = std::env::current_exe().unwrap();
        for (native_frame, hooks, exits) in [("0", "1", true), ("0", "0", false), ("1", "1", false)] {
            let result = std::process::Command::new(&exe)
                .args(["--exact", test, "--nocapture"])
                .env(CHILD, "1")
                .env("DS_NATIVE_FRAME", native_frame)
                .env_remove("DS_NATIVE_SHADOW")
                .env_remove("DS_NATIVE_PASS")
                .env("DS_NATIVE_PASS_HOOKS", hooks)
                .output().unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            let first = " E: title fix 'collision mesh unload keeps a slot index': unexpected bytes at eboot+0xd5372 (another title version?); not applied";
            assert!(stderr.contains(first), "{stderr}");
            if exits {
                assert_eq!(result.status.code(), Some(crate::EXIT_START as i32));
                assert_eq!(stderr.lines().filter(|line| line.contains(" E: title fix ")).count(), 1, "{stderr}");
            } else {
                assert!(result.status.success(), "{stderr}");
            }
        }
    }

}

const NATIVE_PASS_SITES: [(u64, usize, u64); 2] = [
    (0xad8bc0, 6, 0x82d75a35aabe38aa),
    (0xad8fc0, 7, 0xc6a2811b419823ca),
];

// The attachment reader depends on these callers' live stack layouts.
const NATIVE_PASS_ATTACHMENT_PATH: [(usize, usize, u64); 5] = [
    (0xa0a630, 0x196, 0xa77024ff5e6a11eb),
    (0xa05430, 0x236, 0x34ad2918aec78569),
    (0xab6080, 0x28f, 0x571b2ef99456f249),
    (0xa1f3b6, 0x11, 0x479bb4ed3053abf9),
    (0x912080, 0x40a, 0x8bf3edb9f74ec462),
];

struct NativePassPlan {
    attachments: bool,
    counters: bool,
    instance: bool,
    fam2: [bool; 2],
    rows: [bool; 2],
    draw: Result<(), (u64, String)>,
    spot: Option<Result<(), (u64, String)>>,
    cb_init: bool,
    shared_cb_init: bool,
    readers: crate::gpu::native_pass::readers::Plan,
}

// A caller fingerprint can cover a reserved fix's bytes. Read the image
// before the title fixes divert it, then install the planned sites afterwards.
fn prepare_native_pass(image: &[u8], shared_cb_init: bool) -> Result<NativePassPlan, (u64, &'static str)> {
    use crate::gpu::native_pass as np;

    for &(rva, len, expected) in &NATIVE_PASS_SITES {
        let rel = rva as usize;
        if image.get(rel..rel + len).map(fnv1a) != Some(expected) {
            return Err((rva, "fingerprint mismatch"));
        }
    }

    // The existing HLE import records issue identity from r12 only for this
    // call, its suppression wrapper and the direct import thunk.
    for (rva, len, expected) in [
        (0xad8ef4, 34, 0x157140ed946df613),
        (0x1d0b110, 15, 0x68ae6dee99bb4a1d),
        (0x1e77230, 6, 0xfa8585c1ff786c21),
    ] {
        if image.get(rva..rva + len).map(fnv1a) != Some(expected) {
            return Err((rva as u64, "indexed issue fingerprint mismatch"));
        }
    }

    let attachments = NATIVE_PASS_ATTACHMENT_PATH.iter().all(|&(rva, len, expected)| {
        image.get(rva..rva + len).map(fnv1a) == Some(expected)
    });
    let instance = [
        (0xa84de0, 79, 0xc0ba30eccd8c0ff6),
        (0x914200, 72, 0x9188b5248397f560),
        (0x1d10b70, 43, 0x533e5cf584083f6e),
        (0x1d0f040, 10, 0x89d79db05199e749),
        (0x1d0ed70, 45, 0x3381c810cbe28555),
        (0x1d0cbf0, 46, 0xbbb175b0e32d4c34),
    ].into_iter().all(|(rva, len, expected)| {
        image.get(rva..rva + len).map(fnv1a) == Some(expected)
    });
    let fam2 = np::fam2_admit(|rva, len| {
        let at = rva as usize;
        image.get(at..at + len).map(fnv1a)
    });
    let reserved = title_and_walk_spans();
    let mut draw_reserved = reserved.clone();
    draw_reserved.extend(np::FAM2_ROW_SITES.iter().map(|site| (site.rva, site.len)));
    let draw = np::draw_sites::plan(image, &draw_reserved);
    let spot = np::spotcap::requested().then(|| np::spotcap::check_image(image, &reader_reserved_sites()));
    let rows = np::fam2_rows_admit(fam2, |rva, len| {
        let at = rva as usize;
        image.get(at..at + len).map(<[u8]>::to_vec)
    });
    Ok(NativePassPlan {
        attachments,
        counters: native_state_functions_match(image),
        instance,
        fam2,
        rows,
        draw,
        spot,
        cb_init: image.get(0x1d0a4fb..0x1d0a502).map(fnv1a) == Some(0xea3ec3f71d77b206),
        shared_cb_init,
        readers: np::readers::plan_sites(image, &reader_reserved_sites()),
    })
}

fn install_native_pass(
    p: &mut crate::patch::Patcher, ranges: &[(u64, u64)], plan: NativePassPlan, install_readers: bool,
) {
    use crate::gpu::native_pass as np;
    use crate::patch::{GatedHandler, GatedHook};

    let hooks = native_walk_hook_specs();
    match p.hook_group(ranges, &hooks) {
        Ok(()) => {
            // A reader-specific mismatch leaves the existing walk hooks usable.
            let instance = if plan.instance {
                p.hook_group(ranges, &[GatedHook {
                    rva: 0xa84e1f, len: 5, handler: GatedHandler::Registers(np::instance_bind_hook), arg: 0,
                    gate: Some((np::instance_gate_address(), u32::MAX)),
                    timing: None,
                }])
            } else {
                Err((0xa84e1f, "instance input fingerprint mismatch".into()))
            };
            if install_readers {
                np::readers::install_sites(p, ranges, plan.readers, plan.counters, instance);
            }
            if plan.attachments {
                np::ATTACHMENT_TITLE_BASE.store(p.base, Ordering::Release);
            }
            install_native_pass_fam2(p, ranges, plan.fam2, plan.rows);
            np::draw_sites::install(p, ranges, plan.draw);
            if let Some(spot) = plan.spot {
                np::spotcap::install(p, ranges, spot);
            }
            if !plan.shared_cb_init {
                let spec = native_cb_init_spec();
                if plan.cb_init {
                    match p.hook_group(ranges, &[spec]) {
                        Ok(()) => np::cb_init_ready(),
                        Err((rva, reason)) => crate::warn!("NPASS READER_INSTALL label=boot group=seal_order rva={rva:#x} status=refused reason={reason:?}"),
                    }
                } else {
                    crate::warn!(r#"NPASS READER_INSTALL label=boot group=seal_order rva={:#x} status=refused reason="site fingerprint mismatch""#, spec.rva);
                }
            }
            np::install_ready(p.base.checked_add(0xad8f16));
        }
        Err((rva, reason)) => np::reject_site(rva, &reason),
    }
}

pub(crate) fn native_walk_hook_specs() -> [crate::patch::GatedHook; 2] {
    use crate::gpu::native_pass as np;
    use crate::patch::{GatedHandler, GatedHook};

    let handlers: [HookHandler; 2] = [np::walk_entry_hook, np::walk_exit_hook];
    let masks = [np::ADMISSION, np::ACTIVE_WALKS | np::ORDER_WALKS | np::PACKET_WALKS];
    let address = np::gate_address();
    std::array::from_fn(|i| {
        let (rva, len, _) = NATIVE_PASS_SITES[i];
        GatedHook {
            rva, len, handler: GatedHandler::Registers(handlers[i]), arg: 0, gate: Some((address, masks[i])),
            timing: Some(np::cost::diversion_addresses(i)),
        }
    })
}

pub(crate) fn native_cb_init_spec() -> crate::patch::GatedHook {
    use crate::patch::{GatedHandler, GatedHook};
    GatedHook {
        rva: 0x1d0a4fb, len: 7,
        handler: GatedHandler::Registers(crate::engine::handover_cb_init), arg: 0,
        gate: Some((crate::gpu::native_pass::handover::init_gate_address(), u32::MAX)),
        timing: None,
    }
}

fn title_and_walk_spans() -> Vec<(u64, usize)> {
    use crate::gpu::native_pass as np;
    // Title fixes and standalone hooks own these spans. The four STATEFN
    // sites are installed as subscribers by the reader layer.
    NATIVE_PASS_SITES.iter().map(|&(rva, len, _)| (rva, len))
        .chain([(0xa84e1f, 5)])
        .chain(np::FAM2_SITES.iter().map(|site| (site.rva, site.len)))
        .chain(FIXES.iter().map(|fix| (fix.offset as u64, fix.from.0)))
        .collect()
}

pub(crate) fn overlaps_reserved((rva, len): (u64, usize), reserved: &[(u64, usize)]) -> bool {
    reserved.iter().any(|&(other, bytes)| {
        rva < other.saturating_add(bytes as u64) && other < rva.saturating_add(len as u64)
    })
}

fn reader_reserved_sites() -> Vec<(u64, usize)> {
    use crate::gpu::native_pass as np;
    let mut spans = title_and_walk_spans();
    spans.extend(np::draw_sites::guard_spans());
    spans.extend(np::FAM2_ROW_SITES.iter().map(|site| (site.rva, site.len)));
    spans
}

fn native_state_functions_match(image: &[u8]) -> bool {
    use crate::gpu::native_pass::statefn;

    // Retain the existing STATEFN installation checks.
    let expected = [0x94cd0e085e354e36, 0xbd418ed370c09542, 0xcf4dd43b8ab5ca09];
    let checked = statefn::OFFSETS.iter().copied().zip(expected)
        .all(|(rva, hash)| image.get(rva as usize..rva as usize + 24).map(fnv1a) == Some(hash));
    let (at, len, hash) = NATIVE_PASS_ATTACHMENT_PATH[4];
    checked && image.get(at..at + len).map(fnv1a) == Some(hash)
}

// The CPU model consumers. A failed fingerprint or patch refuses only this
// family. It never turns off the first family's hooks.
fn install_native_pass_fam2(
    p: &mut crate::patch::Patcher, ranges: &[(u64, u64)], admitted: [bool; 2], rows: [bool; 2],
) {
    use crate::gpu::native_pass as np;
    use crate::patch::{GatedHandler, GatedHook};

    let hooks: Vec<GatedHook> = np::FAM2_SITES.iter().filter(|site| admitted[site.consumer as usize]).map(|site| {
        let handler: HookHandler = if site.exit { np::fam2_exit_hook } else { np::fam2_entry_hook };
        let address = if site.exit { np::fam2_exit_gate() } else { np::fam2_entry_gate() };
        GatedHook {
            rva: site.rva, len: site.len, handler: GatedHandler::Registers(handler), arg: site.consumer, gate: Some((address, u32::MAX)), timing: None,
        }
    }).collect();
    if hooks.is_empty() {
        return;
    }
    if let Err((rva, reason)) = p.hook_group(ranges, &hooks) {
        np::fam2_patch_refused(hooks.len() as u64);
        crate::warn!("native_pass: second family hooks refused at eboot+{rva:#x} ({reason})");
        return;
    }
    install_native_pass_fam2_rows(p, ranges, rows);
}

// The row marker of the second family: one hook before each call of the
// per-row issue function. It has its own fingerprints and shape check, and a
// refusal removes only the marker. The entry and exit hooks stay.
fn install_native_pass_fam2_rows(p: &mut crate::patch::Patcher, ranges: &[(u64, u64)], ready: [bool; 2]) {
    use crate::gpu::native_pass as np;
    use crate::patch::GatedHook;

    let hooks: Vec<GatedHook> = np::FAM2_ROW_SITES.iter().enumerate()
        .filter(|(_, site)| ready[site.consumer as usize])
        .map(|(index, _)| np::fam2_row_spec(index))
        .collect();
    if hooks.is_empty() {
        return;
    }
    match p.hook_group(ranges, &hooks) {
        Ok(()) => np::fam2_rows_installed(ready),
        Err((rva, reason)) => {
            np::fam2_rows_refused(hooks.len() as u64);
            crate::warn!("native_pass: row marker hooks refused at eboot+{rva:#x} ({reason})");
        }
    }
}

/// Applies the fixes to the main executable (`ranges`: its functions, for
/// inserted code).
pub fn apply(p: &mut crate::patch::Patcher, ranges: &[(u64, u64)]) {
    let observe_boot = diagnostic_host::admits(HleCallback::Observer(Observation::LifetimeRow), || {
        crate::gpu::native_observe::boot_level() != 0
    });
    let native_boot = crate::gpu::native_pass::requested_at_boot();
    let stop_on_failure = crate::gpu::native_pass::strict_hooks_at_boot();
    if observe_boot {
        vis::set_title_image(p.base, p.image.len() as u64);
    }
    if std::env::var("DS_TITLEFIX").ok().as_deref() == Some("0") {
        if native_boot {
            crate::gpu::native_pass::memory::reserve(false, || 0);
            title_fix_failure(stop_on_failure, format_args!(
                "title fixes off (DS_TITLEFIX=0) reason=\"native pass requires title fixes\""
            ));
        }
        if observe_boot {
            let sites = FIXES.iter().filter_map(|f| match &f.change {
                Change::Observe { at, .. } | Change::ObserveShared { at, .. } | Change::ObserveDepth { at } => Some(native_site(p, f, *at, false)),
                Change::Readback => Some(native_site(p, f, 0, false)),
                Change::Hook { at, .. } if vis::walk_site(f.offset as u64) => Some(native_site(p, f, *at, false)),
                _ => None,
            }).collect();
            let _ = NATIVE_SITES.set(sites);
        }
        crate::info!("title fixes off (DS_TITLEFIX=0)");
        return;
    }
    crate::dispmode::init();
    crate::pcsettings::convar::init(p.base, p.image);
    crate::gamestep::init(p.base);
    crate::jobidle::set_image(p.base, p.image.len());
    if observe_boot {
        crate::gpu::native_observe::upper::prepare_callers(p.base, p.image, ranges);
    }
    let cb_init_census = diagnostic_host::admits(HleCallback::Observer(Observation::CommandBufferInitWitness), || {
        selected(Some("DS_KCO"))
    });
    let shared_cb_init = observe_boot || cb_init_census;
    let native = native_boot.then(|| prepare_native_pass(p.image_view(), shared_cb_init));
    let rejected = usize::from(native.as_ref().is_some_and(Result::is_err));
    install_title_then_native(p, |p| apply_title_fixes(p, ranges, &FIXES, observe_boot, native_boot, stop_on_failure),
        native.map(|result| move |p: &mut crate::patch::Patcher| match result {
            // The native shadow reads the title's calls through the reader sites, so its boot installs them too.
            Ok(plan) => install_native_pass(p, ranges, plan, stop_on_failure || crate::gpu::native_pass::shadow_requested()),
            Err((rva, reason)) => crate::gpu::native_pass::reject_site(rva, reason),
        }), rejected);
    // The draw layer's hooks (`DS_LIVE_DRAWLAYER=1`, live native frame): the title's own encoder-layer setters and draw wrappers.
    crate::gpu::native_frame::drawlayer::install_title(p, ranges, native_boot, &reader_reserved_sites());
    if native_boot {
        crate::gpu::native_pass::memory::reserve(false, || 0);
        crate::gpu::native_pass::finish_startup_handover();
    }
    // The idle job workers' sleep needs all three of its hooks.
    if (1..=3).all(|i| APPLIED[i].load(Ordering::Relaxed)) {
        crate::jobidle::enable();
    }
    // Raw mouse look needs both of its hooks.
    if (4..=5).all(|i| APPLIED[i].load(Ordering::Relaxed)) {
        crate::camhook::enable();
    }
}

fn install_title_then_native(
    p: &mut crate::patch::Patcher,
    install_titles: impl FnOnce(&mut crate::patch::Patcher) -> (usize, usize),
    install_native: Option<impl FnOnce(&mut crate::patch::Patcher)>,
    rejected: usize,
) {
    let (expected, installed) = install_titles(p);
    log_titlefix(p, expected, installed, expected - installed + rejected);
    if let Some(install_native) = install_native {
        p.begin_native_arena(rejected);
        install_native(p);
        p.finish_native_arena();
    }
}

fn log_titlefix(p: &crate::patch::Patcher, expected: usize, installed: usize, rejected: usize) {
    let (arena_used, arena_free) = p.arena_usage();
    crate::info!("TITLEFIX expected={expected} installed={installed} rejected={rejected} arena_used={arena_used} arena_free={arena_free}");
}

fn title_fix_failure(stop_on_failure: bool, message: std::fmt::Arguments<'_>) {
    if stop_on_failure {
        crate::gpu::native_pass::memory::reserve(false, || 0);
    }
    crate::error!("{message}");
    if stop_on_failure {
        // The error logger flushes this line. Exit here, before any native
        // site installs and before the loader can start the title.
        std::process::exit(crate::EXIT_START as i32);
    }
}

fn depth_fixes(native_frame: bool, diagnostic: bool) -> (bool, bool) {
    (native_frame || !diagnostic, !native_frame && diagnostic)
}

fn apply_title_fixes(
    p: &mut crate::patch::Patcher, ranges: &[(u64, u64)], table: &[Fix],
    observe_boot: bool, native_boot: bool, stop_on_failure: bool,
) -> (usize, usize) {
    let mut sites = Vec::new();
    let native_frame = crate::gpu::native_frame::selected();
    let live_readback = native_frame && crate::gpu::native_frame::live::requested();
    let readback_census = diagnostic_host::admits(HleCallback::Observer(Observation::ReadbackObservation), || {
        selected(Some("DS_RB_CENSUS"))
    });
    let readback = ReadbackCallbacks::new(live_readback, readback_census, observe_boot).hook();
    let depth_diagnostic = std::env::var_os("DS_CULLREAD_DIAG").is_some();
    let (depth_wait, legacy_depth_diagnostic) = depth_fixes(native_frame, depth_diagnostic);
    if depth_diagnostic && !legacy_depth_diagnostic {
        crate::info!("cullread_diag_needs_old_core: using the native depth wait");
    }
    // The version table and its startup predicates determine the expected
    // entries before any fingerprint check can fail or any patch can run.
    let mut planned = Vec::new();
    for (i, f) in table.iter().enumerate() {
        let (observe, legacy, site) = match &f.change {
            Change::Readback => {
                (observe_boot, readback.is_some(), observe_boot.then(|| native_site(p, f, 0, live_readback || readback_census)))
            }
            Change::ObserveDepth { at } => {
                let site = observe_boot.then(|| native_site(p, f, *at, depth_wait));
                (observe_boot && depth_wait, depth_wait, site)
            }
            Change::Hook { .. } if f.only_with == Some("DS_CULLREAD_DIAG") => (false, legacy_depth_diagnostic, None),
            Change::Hook { .. } if f.only_with == Some("DS_ALLOC_CENSUS") => {
                let census = diagnostic_host::admits(HleCallback::Observer(Observation::AllocationWitness), || selected(f.only_with));
                (false, census, None)
            }
            Change::Observe { at, legacy, .. } | Change::ObserveShared { at, legacy, .. } => {
                let observe = observe_boot && selected(f.only_with);
                let legacy = legacy.as_ref().is_some_and(|h| {
                    if h.only_with == Some("DS_KCO") {
                        diagnostic_host::admits(HleCallback::Observer(Observation::CommandBufferInitWitness), || selected(h.only_with))
                    } else {
                        selected(h.only_with)
                    }
                });
                let site = observe_boot.then(|| native_site(p, f, *at, legacy));
                (observe, legacy, site)
            }
            Change::Hook { at, .. } if observe_boot && vis::walk_site(f.offset as u64) => {
                let legacy = selected(f.only_with);
                (legacy, legacy, Some(native_site(p, f, *at, legacy)))
            }
            _ => (false, selected(f.only_with), None),
        };
        let handover_init = f.offset == 0x1d0a4fb && native_boot && (observe || legacy);
        if !observe && !legacy && !handover_init {
            sites.extend(site);
            continue;
        }
        planned.push((i, f, observe, legacy, handover_init, site));
    }
    let expected = planned.len();
    let mut installed = 0;
    for (i, f, observe, legacy, handover_init, mut site) in planned {
        let actual_hash = match site {
            Some(site) => site.actual_hash,
            None => p.image.get(f.offset..f.offset + f.from.0).map(fnv1a),
        };
        if actual_hash != Some(f.from.1) {
            if stop_on_failure { log_titlefix(p, expected, installed, 1); }
            title_fix_failure(stop_on_failure, format_args!(
                "title fix '{}': unexpected bytes at eboot+{:#x} (another title version?); not applied", f.name, f.offset
            ));
            sites.extend(site);
            continue;
        }
        let mut observe_applied = observe;
        let done = if handover_init {
            let rva = f.offset as u64;
            let result = if observe {
                p.hook_native_shared(rva, ranges, cb_init_dispatch as *const () as u64, 1 | (u32::from(legacy) << 1))
                    .map(|_| ())
            } else {
                p.hook_native_shared(rva, ranges, cb_init_dispatch as *const () as u64, 2).map(|_| ())
            };
            if result.is_ok() {
                crate::gpu::native_pass::cb_init_ready();
            }
            result
        } else { match &f.change {
            Change::Readback => {
                let (handler, flags) = readback.expect("selected readback hook");
                let rva = f.offset as u64;
                let handler = handler as usize as u64;
                if observe && (live_readback || readback_census) {
                    p.hook_native_shared(rva, ranges, handler, flags)
                } else if observe {
                    p.hook_native_observe(rva, ranges, handler, flags, group::VISIBILITY)
                } else {
                    p.hook(rva, ranges, handler, flags)
                }.map(|_| ())
            }
            Change::ObserveDepth { at } => {
                let rva = (f.offset + at) as u64;
                let counter = RUNS[i].as_ptr() as u64;
                if observe {
                    let compare = &p.image_view()[rva as usize..rva as usize + f.from.0];
                    let replaced = crate::cullread::hold_observe_code(counter, compare)
                        .map_err(|e| format!("assemble: {e}"))
                        .and_then(|(code, offset)| p.replace(rva, ranges, &code).map(|addr| addr + offset));
                    match replaced {
                        Ok(ip) => {
                            crate::gpu::native_observe::visibility::set_depth_compare_ip(ip);
                            Ok(())
                        }
                        Err(e) => {
                            crate::warn!("title fix '{}' at eboot+{:#x}: {e}; observation not applied", f.name, f.offset);
                            observe_applied = false;
                            p.insert(rva, ranges, &crate::cullread::hold_code(counter)).map(|_| ())
                        }
                    }
                } else {
                    p.insert(rva, ranges, &crate::cullread::hold_code(counter)).map(|_| ())
                }
            }
            Change::Insert { at, code } => p.insert((f.offset + at) as u64, ranges, &code(RUNS[i].as_ptr() as u64)).map(|_| ()),
            Change::Hook { at, handler } if observe => p.hook_native_shared((f.offset + at) as u64, ranges, *handler as usize as u64, i as u32).map(|_| ()),
            Change::Hook { at, handler } => p.hook((f.offset + at) as u64, ranges, *handler as usize as u64, i as u32).map(|_| ()),
            Change::TemporalView { handler } => p.hook_native_shared(
                f.offset as u64, ranges, *handler as usize as u64, 0,
            ).map(|_| ()),
            Change::Observe { at, group, handler, legacy: original }
            | Change::ObserveShared { at, group, handler, legacy: original } => {
                let rva = (f.offset + at) as u64;
                match (observe, original.as_ref().filter(|_| legacy)) {
                    (true, None) => p.hook_native_observe(rva, ranges, *handler as usize as u64, i as u32, *group),
                    (true, Some(original)) if matches!(&f.change, Change::ObserveShared { .. }) => {
                        p.hook_native_shared(rva, ranges, original.handler as usize as u64, i as u32)
                    }
                    (true, Some(_)) => p.hook_native_shared(rva, ranges, native_and_legacy as *const () as u64, i as u32),
                    (false, Some(original)) => p.hook(rva, ranges, original.handler as usize as u64, i as u32),
                    (false, None) => unreachable!(),
                }.map(|_| ())
            }
        }};
        if let Some(site) = site.as_mut() {
            site.installed = observe_applied && done.is_ok();
        }
        sites.extend(site);
        if done.is_ok() {
            installed += 1;
        }
        match done {
            Ok(()) if legacy => {
                APPLIED[i].store(true, Ordering::Relaxed);
                crate::info!("title fix '{}' at eboot+{:#x} ({}): {}", f.name, f.offset, f.kind, f.why);
            }
            Ok(()) => {}
            Err(e) => {
                if stop_on_failure { log_titlefix(p, expected, installed, 1); }
                title_fix_failure(stop_on_failure, format_args!(
                    "title fix '{}' at eboot+{:#x}: {e}; not applied", f.name, f.offset
                ));
            }
        }
    }
    if observe_boot {
        let _ = NATIVE_SITES.set(sites);
    }
    (expected, installed)
}

/// For the status report: how often the applied fixes' code ran.
pub fn status() -> String {
    let runs: Vec<String> = FIXES
        .iter()
        .enumerate()
        // (The engine map's inserted code keeps no count: `engine` reports it.)
        .filter(|(i, f)| APPLIED[*i].load(Ordering::Relaxed) && matches!(f.change, Change::Insert { .. } | Change::ObserveDepth { .. }) && !f.kind.starts_with("engine map"))
        .map(|(i, f)| format!("'{}' ran {} times", f.name, RUNS[i].load(Ordering::Relaxed)))
        .collect();
    let fixes = if runs.is_empty() { String::new() } else { format!("    title fixes: {}\n", runs.join(", ")) };
    fixes + &crate::cullread::status() + &crate::cpudraw::status() + &crate::jobidle::status() + &crate::gamestep::status() + &crate::camhook::status() + &crate::vgdiag::status() + &crate::dispmode::status() + &crate::pcsettings::store::status()
}
