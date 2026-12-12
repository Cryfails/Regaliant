# System requirements

[Back to the main page](../README.md)

## Tested

One PC: Ryzen 9 5900X (12 cores), 32 GB of memory, NVIDIA RTX 4090, Windows 11. Smaller PCs and cards were simulated on it, as below. That shows how much memory the game needs, but not how fast a smaller card is.

## Memory

Measured on that PC: the game reserves about 24 to 32 GB of memory and page file. 32 GB is recommended. In a simulation of a 16 GB PC with Chrome and Discord open, the game kept its frame rate in the tested walks with fighting and reloads. A real 16 GB PC has not been tested. With 16 GB, keep Windows' page file on automatic and about 30 GB free on the system drive.

## Graphics card

The card needs Vulkan 1.3. Only an RTX 4090 was tested. Smaller cards were simulated on it by giving the game less video memory.

- **12 GB or more:** the game fits.
- **8 GB:** the game gives back textures it is not using and makes them again when needed. In the simulation it played the tested walks at 2 to 4 fps below the 4090's own rate, with some more short stutters.
- **6 GB:** Texture Detail on Automatic picks Reduced, smaller textures that fit. In the simulation the walks played at about the 8 GB card's rate.
- **4 GB or less:** not tested with the new renderer.

Graphics features, from the cards' published Vulkan support (not tested):

- NVIDIA GTX 900 series and newer have what the game needs.
- AMD and Intel graphics cards have not been tested with the new renderer. The renderer uses only standard Vulkan features on them.
- Frame generation: DLSS Frame Generation needs an RTX 40 or RTX 50 card, and 3x and 4x need an RTX 50 (not tested). Other cards get FSR Frame Generation.

## Processor

The game's own code runs on the processor, so its single-core speed matters most. The processor needs AVX2, as the game's PS5 code uses it.
