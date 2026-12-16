## Performance fork notes (based on Regaliant 0.2.2)

This branch is upstream Regaliant 0.2.2 plus performance work (first made on 0.2.1, merged onto 0.2.2 with every upstream fix kept). Nothing here changes what the game draws. The same commands run with the same results, only scheduled and prepared better.

### What changed

**Stutter (the biggest win)**
- Graphics and compute pipelines the game has used before are now built ahead of time, before the draw or dispatch that needs them. Before this, a warm run still built about 550 pipelines at draw time (about 1 second of stalls in total). Now about 1 graphics and 10 compute pipelines are built at draw time. The worst frame while turning in Boletarian Palace dropped from about 38 ms to about 25 ms.
- Pipeline recipes are learned and kept between runs, and readiness work is given priority.
- Prepared pipelines stay usable during level loads (this fixes a hang).

**Texture streaming**
- Streamed texture parts are prepared before their first fill, and their views are registered ahead of use.
- Pending sparse buffer changes are indexed instead of searched.

**Command submission**
- Finished command lists are handed to the recorder once per lane and submission.
- An idle submitter sends long ready stretches of work early, and can take a second ready stretch per frame.
- Executor labels live in bounded tables, and cold memory mirror pages are retired in small slices instead of all at once.

**GPU transfers**
- Redundant transfers are skipped, and display targets are lent out until their next write.
- VK_KHR_maintenance8 is used where the driver offers it, for direct color-to-depth copies.

**Translated shaders**
- Identical integer address math and range checks are shared in compute shaders.
- Fixed command record reads are reused along paths that always run them.
- Buffer reads fetch a second word only when the bytes cross a word boundary, share one alignment branch, and use the real format width.

**Fixed: black sky and rainbow fog (also in upstream 0.2.0, 0.2.1 and 0.2.2)**
- About one launch in five, parts of the sky and fog in Boletaria turned black, purple or green and stayed that way. The cause: a copy of game memory to the GPU could land on top of a lighting probe counter the GPU had just written, so thousands of probes were never lit. Copies that overlap GPU writes not yet landed now wait for them. 8 of 8 test launches were clean afterwards, with no measurable cost. (On by default; `DS_NATIVE_IMPORT_READY=0` turns it off.)

**Draw streaming**
- Long draw batches are handed to the GPU every 128 draws instead of waiting for the whole batch (+0.4 to +0.7 fps in 1-1). (On by default; `DS_NATIVE_STREAM128=0` turns it off.)

**Diagnostics**
- The stall watch now works when only the native renderer presents, and stall reports include the pipeline workers.

### Measured results

Measured on 0.2.1. 4K output, Ultra, RTX 4090, same walk route each run (fps):

| | 1-1 standing | 1-1 turning | 4-2 standing | 4-2 turning |
|---|---|---|---|---|
| Upstream 0.2.1, native | 53.8 | 54.2 | 59.9 | 60.6 |
| This branch, native | 55.5 to 56.7 | 56.1 to 57.2 | 62.1 to 62.5 | 63.5 to 63.7 |
| This branch, DLSS Balanced | 64 to 66 | 66 to 68 | 76 to 78 | 77 to 80 |
| This branch, DLSS Performance | 67.0 | 68.2 | 79.3 | 81.4 |

- With DLSS Balanced or Performance, 4-2 holds 60 fps with no frames over 16.7 ms.
- In 1-1, DLSS still has 2 to 6 % of frames slightly over 16.7 ms (most at 17 to 18 ms).
- Native 4K Ultra in 1-1 is limited by the game's own GPU work, and does not yet hold 60 fps.

- Measured but not kept (within run noise): narrower GPU barriers, record-copy barriers, earlier draw refill, vector write-back, descriptor reuse, a separate async compute queue (a net loss), and a SPIR-V optimizer pass over the hottest shaders (0.06 ms). The Ultra extras over the PS5 settings (finest tessellation, 16x filtering) cost about 0.1 ms.

<p align="center"><img src="assets/regaliant-logo.png" alt="Regaliant" width="560"></p>

<p align="center">
  <a href="https://discord.gg/rSr5JhxxtZ"><img src="https://img.shields.io/badge/Discord-Join%20the%20server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join the Discord" height="48"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/SulphurS16/Regaliant/releases/latest"><img src="https://img.shields.io/badge/Download-Latest%20release-2EA043?style=for-the-badge&logo=github&logoColor=white" alt="Download the latest release" height="48"></a>
</p>

<p align="center"><b><a href="https://discord.gg/rSr5JhxxtZ">Join the Discord</a></b> for news, help and more ports. <b><a href="https://github.com/SulphurS16/Regaliant/releases/latest">Download the latest release</a></b> to play.</p>

Regaliant is an unofficial PC port of Demon's Souls (PS5) for Windows. It runs the game's own PS5 program from your copy of the game, with no CPU emulation. The PS5's system libraries are reimplemented for Windows, and the native renderer, made for PC graphics cards, draws the game with Vulkan.

**You need your own copy of the game.** Regaliant contains no game data, no game code and no keys, and it decrypts nothing. It needs Demon's Souls for PS5 (PPSA01341, or the US release PPSA01342) at version 01.007.000, with its executable and two libraries decrypted. See the [install guide](docs/install.md).

Not affiliated with, endorsed or sponsored by Sony Interactive Entertainment, Bluepoint Games, FromSoftware or any other rights holder. Demon's Souls is a trademark of Sony Interactive Entertainment.

This is an early version. Since 0.2.0 the native renderer draws the game. It works from what the game already knows about each frame instead of translating the PS5's graphics commands one by one.

## Features

- No CPU emulation: the game's own x86-64 code runs directly on your processor.
- A PC tab in the game's own SETTINGS screen. Most settings take effect at once.
- Windowed, borderless or exclusive fullscreen with a choice of monitor, resolution and refresh rate.
- 16:9, 16:10, 21:9 and 32:9 without stretching. A wider screen shows more to the sides, and the HUD can stay in a 16:9 or 21:9 area.
- HDR output through the game's own HDR mode.
- NVIDIA DLSS, AMD FSR and Intel XeSS, fed the game's own motion vectors and jitter: upscaling to your screen's resolution (Quality, Balanced, Performance, Ultra Performance) or anti-aliasing at it (Native AA). DLSS needs NVIDIA's DLSS file, which the launcher can download for you.
- Frame generation: DLSS Frame Generation on RTX 40 and RTX 50 cards (3x and 4x on RTX 50), and FSR Frame Generation on other cards.
- Every language of the game's releases, Thai, Korean and Chinese included.
- Render scale, sharpening, quality presets, geometry detail, texture detail, shadow distance, texture filtering, bloom and vignette.
- A frame rate limit of 30, 60 or uncapped. The game keeps its normal speed at any frame rate.
- A performance overlay with the frame rate, its 1% and 0.1% lows, the frames frame generation adds, and the CPU, GPU and memory use.
- Even frame pacing at any refresh rate, with G-SYNC and FreeSync.
- Keyboard and mouse with raw mouse look, a mouse pointer in menus and prompts for the keys you bound. Every key can be changed in the game.
- Xbox and PlayStation controllers with their own button prompts. A DualSense works directly over USB or Bluetooth, without Steam Input.
- 5.1 and 7.1 sound, and headphone output of the game's 3D sound, also through Windows Sonic or Dolby Atmos for Headphones.
- Trophies as achievements with a pop-up and a list.
- A launcher that checks your game files, sets the display before the game starts, prepares the shaders ahead from the game's files (once, about 20 minutes on a fast PC, longer on others), backs up, restores and imports saves, offers a safe mode, and updates Regaliant when you choose.
- The game can also be one .zar archive, about two thirds of the folder's size and read in place. The launcher makes one from your game folder ([what you trade](docs/install.md#save-disk-space-with-a-zar-archive)).

## Performance

On the main test PC (Ryzen 9 5900X, RTX 4090) at 1440p with the default settings, the game runs at 45 to 60 fps in most places and 35 to 45 in the busiest ones. Frame generation nearly doubles the frames shown. The processor's single-core speed matters most.

Shader preparation happens once. The first time you press Play, the launcher compiles the game's shaders from its files: about 20 minutes on a fast PC, longer on others. After that the game starts right away. After a graphics driver update the launcher compiles them again.

## Known issues

- In a window on a 144 or 165 Hz screen the game shows an even 48 or 55 fps. Borderless or fullscreen with G-SYNC or FreeSync, or a 120 Hz screen, gives 60 ([more](docs/settings.md#frame-rate-and-refresh-rate)).
- A level's first arrival and some first effects can still pause briefly.
- Sometimes fog turns the distance or the whole screen black, white, green or blue. Restarting the game clears it.
- A full playthrough has not been tested.
- AMD and Intel graphics cards and HDR screens have not been tested with the native renderer. PCs with 16 GB of memory and 6 or 8 GB cards were simulated on the test PC.
- Online features are not available. The game plays offline.

See [all known issues](docs/known-issues.md). Found a bug? Here is [how to report a bug](docs/report-a-bug.md).

## Roadmap

Goals, roughly in order. They are aims, not promises or dates.

- A steady 60 fps everywhere, the busiest places included, then higher frame rates for high-refresh screens.
- Shorter shader preparation, then none. Shaders get compiled in the background while you play, without stutter.
- A native Linux build, once the Windows version runs stable. Until then, Linux, Proton and the Steam Deck are not supported.
- Mod support: a mods folder whose files the game loads in place of its own, so mods never change your game files.
- Online play: messages, bloodstains, co-op and invasions through a community server. This is the biggest goal and the furthest off.

## More

- [Install, update and uninstall](docs/install.md)
- [Controls](docs/controls.md)
- [Settings and saves](docs/settings.md)
- [System requirements](docs/requirements.md)
- [How it works](docs/how-it-works.md)
- [Building from source](docs/building.md)
- [License](docs/license.md)

Regaliant is free software under the GNU General Public License version 3 or later, with an additional permission for DLSS and XeSS. See [License](docs/license.md).

Please don't share game files, keys, decrypted files or download links in this project's issues or on the Discord.
