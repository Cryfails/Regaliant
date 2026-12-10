# Demon's Souls on Windows with Regaliant

The game's CPU instructions run directly on the PC. Its graphics code sees a PS5-style GPU command interface. The old core, Regaliant's current graphics engine, reads the game's stream of GPU commands and state changes. It reads game memory to resolve the render settings and identify the buffers and textures bound to each draw. It then issues the work again as Vulkan commands.

These steps can cause spikes in frame time. The CPU spends time reading draw state and checking whether earlier writes are visible to the GPU. A draw can wait for a buffer transfer or for another thread to hand off a job. When the CPU needs a result from the GPU, it can also stall until the GPU finishes the work and transfers the result back.

## What this fork is for

A native Vulkan renderer is in development to replace GPU emulation across the whole game. When the game marks a draw ready, the renderer will read its arguments, render state and resource versions directly from the game's data structures. It will build the Vulkan draw with its shader objects and resource bindings ready before command recording. Recording each draw will bypass console command decoding and shader or pipeline lookups.

Shader preparation will use the existing translator. First setup will compile the full shader set for the installed graphics card and driver. Only a change of card or driver will trigger fresh compilation. Later runs will load compatible shader binaries before play. The target is zero on-demand shader compilation or loading during gameplay.

Reusable buffers and textures will stay in device-local memory on the graphics card. Only changed data will be staged for transfer. The renderer will track CPU and GPU ownership for each resource version and explicitly order reads and writes. It will read GPU results back only when the game consumes them and process large groups of draws in bounded chunks. PC native graphical settings like shadow quality and draw distance will have their own controls within the game's settings menu.

<p align="center"><img src="assets/regaliant-logo.png" alt="Regaliant" width="560"></p>

<p align="center">
  <a href="https://discord.gg/rSr5JhxxtZ"><img src="https://img.shields.io/badge/Discord-Join%20the%20server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join the Discord" height="48"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/SulphurS16/Regaliant/releases/latest"><img src="https://img.shields.io/badge/Download-Latest%20upstream%20release-2EA043?style=for-the-badge&logo=github&logoColor=white" alt="Download the latest upstream release" height="48"></a>
</p>

<p align="center"><b><a href="https://discord.gg/rSr5JhxxtZ">Join the Discord</a></b> for news, help and more ports. <b><a href="https://github.com/SulphurS16/Regaliant/releases/latest">Download the latest upstream release</a></b> to play.</p>

## What we are working on

Today Regaliant works more like an emulator than a port. For every draw it reads the PS5 graphics commands the game wrote, looks up in the game's memory everything that draw points to, and rebuilds it for Vulkan on the processor. It also keeps two memories in step, the game's and the graphics card's, by copying and tracking.

The goal is a native port. The game stays exactly as it is: its own tables, its own memory layout, its own draw and load calls. The PC learns to read them directly, instead of turning each draw into something else:

- **Loading:** textures, models and shaders become graphics card objects once, when the game loads them, instead of being found again every frame.
- **Drawing:** draws are taken from the game's own draw layer, above the PS5 graphics library, where the game still knows what each draw is.
- **Memory:** small tables the game writes every frame are read in place by the card, large static data lives on the card, and card results are copied back only when the game really reads them.

The first step only observes: a test build that checks that every draw and every resource of a frame passes through those points, before any rendering changes. Until the native path is faster, the current renderer stays the default, and it is the speed to beat.

Regaliant is an unofficial PC port of Demon's Souls (PS5) for Windows. It runs the game's own PS5 program from your copy of the game, with no CPU emulation. The PS5's system libraries are reimplemented for Windows, and the game's graphics run on Vulkan.

**You need your own copy of the game.** Regaliant contains no game data, no game code and no keys, and it decrypts nothing. It needs Demon's Souls for PS5 (PPSA01341) at version 01.007.000, with its executable and two libraries decrypted. See the [install guide](docs/install.md).

Not affiliated with, endorsed or sponsored by Sony Interactive Entertainment, Bluepoint Games, FromSoftware or any other rights holder. Demon's Souls is a trademark of Sony Interactive Entertainment.

The upstream release is an early version.

## Features

- No CPU emulation: the game's own x86-64 code runs directly on your processor.
- A PC tab in the game's own SETTINGS screen. Most settings take effect at once.
- Windowed, borderless or exclusive fullscreen with a choice of monitor, resolution and refresh rate.
- 16:9, 16:10, 21:9 and 32:9 without stretching. A wider screen shows more to the sides.
- HDR output through the game's own HDR mode.
- NVIDIA DLSS, AMD FSR and Intel XeSS, fed the game's own motion vectors and jitter: upscaling to your screen's resolution (Quality, Balanced, Performance, Ultra Performance) or anti-aliasing at it (Native AA). DLSS needs NVIDIA's DLSS file, which the launcher can download for you.
- Render scale, sharpening, quality presets, geometry detail, shadow distance, texture filtering, bloom and vignette.
- A frame rate limit of 30, 60 or uncapped. The game keeps its normal speed at any frame rate.
- A performance overlay with the frame rate, its 1% and 0.1% lows, and the CPU, GPU and memory use.
- Even frame pacing at any refresh rate, with G-SYNC and FreeSync.
- Keyboard and mouse with raw mouse look, a mouse pointer in menus and prompts for the keys you bound. Every key can be changed in the game.
- Xbox and PlayStation controllers with their own button prompts. A DualSense works directly over USB or Bluetooth, without Steam Input.
- 5.1 and 7.1 sound, and headphone output of the game's 3D sound, also through Windows Sonic or Dolby Atmos for Headphones.
- Trophies as achievements with a pop-up and a list.
- A launcher that checks your game files, sets the display before the game starts, prepares the shaders ahead (the game plays itself in the background, hidden and silent, once: about an hour on a fast PC, longer on others), backs up, restores and imports saves, offers a safe mode, and updates Regaliant when you choose.
- The game can also be one .zar archive, about two thirds of the folder's size and read in place. The launcher makes one from your game folder ([what you trade](docs/install.md#save-disk-space-with-a-zar-archive)).

## Performance

On the upstream base, the game runs at 60 fps or close to it in many places, and lower in the busiest ones: about 40 to 55 fps there on the main test PC (Ryzen 9 5900X, RTX 4090). The processor's single-core speed matters most.

Shader preparation happens once. The first time you press Play, the game plays itself in the background, hidden and silent, to prepare its shaders: about an hour on a fast PC, longer on others. After that the game starts right away. After a graphics driver or port update, the launcher only compiles them again, without the self-play.

## Known issues

- In a window on a 144 or 165 Hz screen the game shows an even 48 or 55 fps. Borderless or fullscreen with G-SYNC or FreeSync, or a 120 Hz screen, gives 60 ([more](docs/settings.md#frame-rate-and-refresh-rate)).
- Shaders the preparation did not meet (rare effects, spells) still compile on first sight, and a level's first arrival can pause briefly.
- A full playthrough has not been tested.
- AMD and Intel graphics cards, HDR screens and 16 GB of memory have not been tested.
- Online features are not available. The game plays offline.

See [all known issues](docs/known-issues.md). Found a bug? Here is [how to report a bug](docs/report-a-bug.md).

## Roadmap

Upstream's goals, roughly in order. This list gives no promises or dates.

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
