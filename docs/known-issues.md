# Known issues

[Back to the main page](../README.md)

- The frame rate is below 60 in the busiest places: about 35 to 45 fps at 1440p on the tested PC.
- In a window on a 144 or 165 Hz screen the game shows an even 48 or 55 fps. Borderless or fullscreen with G-SYNC or FreeSync, or a 120 Hz screen, gives 60 ([more](settings.md#frame-rate-and-refresh-rate)).
- A level's first arrival and some effects the first time they show can still pause briefly. On a slower PC the shader preparation takes longer than 20 minutes, and the launcher says how long.
- Areas, bosses and the story were reached by the developer's shortcuts in testing. A full playthrough has not been made.
- Water outside the Nexus can show bands. Some other rare picture faults are known.
- A single black frame can flash as a load begins.
- On GTX 10 series cards the game can still stop at its start with the graphics card not responding (issue #66). The fixes tried so far did not help there.
- On some AMD cards the sky or shadows could turn black in places (issue #68). This version has a fix that is not yet tested on such a card.
- After several level changes, parts of an older picture can stay in bright glows, and the character can look white in character creation (issue #61). Restarting the game clears it.
- Rarely, the distance can turn blue for some seconds after a level loads. Please report it with your log if it stays.
- On RTX 50, AMD and Intel cards the opening's lightning can flash odd colours for a moment.
- The sky in the opening cutscene is a little darker than on PS5. Some light shafts look softer too.
- HDR has not been seen on an HDR screen yet.
- AMD and Intel graphics cards have not been tested with the native renderer.
- Frame generation's 3x and 4x need an RTX 50 card and have not been tested.
- On 8 GB cards the game gives back textures it is not using and makes them again when needed, which costs a few frames a second and some short stutters. On 6 GB cards Texture Detail on Automatic picks Reduced textures. Cards with less than 6 GB have not been tested with the native renderer.
- PCs with 16 GB of memory have not been tested on a real PC. A simulation of one with Chrome and Discord open played the tested levels at full speed. 32 GB is recommended.
- Online features (messages, bloodstains, co-op and invasions) are not available. The game plays offline.
- Linux, Proton and the Steam Deck are not supported yet.

Found a bug that is not here? See [how to report a bug](report-a-bug.md).
