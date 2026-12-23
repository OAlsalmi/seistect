# 3D Seismic Bricked Format (`.sbrk`) & LOD Guide

SeisTect stores multi-gigabyte 3D seismic volumes in its native **`SEISBRK2` (`.sbrk`)** bricked format so inline, crossline, time/depth slices, and 3D overview rendering stay fast with bounded RAM usage.

## 1. How the Bricked Format Works

![How 3D Seismic Bricked Format (.sbrk) Works](images/sbrk_bricked_format.jpg)

- **Traditional SEG-Y** stores traces sequentially — reading an inline is contiguous, but reading a crossline or time slice (Z-slice) requires seeking across almost the entire file.
- **Bricked `.sbrk`** divides the 3D volume into **`64 × 64 × 64` sample bricks** (`1 MB` uncompressed in `float32`), each stored contiguously with byte-shuffled LZ4 compression (and `0 B` sentinels for all-zero/dead-trace bricks).
- For any voxel `(i, x, z)`:
  - **Brick ID:** `(bi, bx, bz) = (i // 64, x // 64, z // 64)`
  - **Offset inside brick:** `(li, lx, lz) = (i % 64, x % 64, z % 64)`
- Reading a slice only loads the thin layer of bricks intersecting that slice into a bounded LRU/CLOCK cache, so scrolling across the next 64 consecutive slices needs **zero disk reads**.

### Minimal Python + NumPy Pseudocode

```python
import math
from functools import lru_cache
import numpy as np

BRICK = 64  # 64 x 64 x 64 float32 samples = 1 MB uncompressed

class BrickedVolume:
    def __init__(self, path):
        self.file = open(path, "rb")
        self.ni, self.nx, self.nz = read_header(self.file)
        self.nb_i = math.ceil(self.ni / BRICK)
        self.nb_x = math.ceil(self.nx / BRICK)
        self.nb_z = math.ceil(self.nz / BRICK)
        self.table = read_brick_table(self.file, self.nb_i, self.nb_x, self.nb_z)

    @lru_cache(maxsize=256)
    def read_brick(self, bi, bx, bz):
        offset, size = self.table[bi, bx, bz]
        if size == 0:
            return np.zeros((BRICK, BRICK, BRICK), dtype=np.float32)
        self.file.seek(offset)
        raw = decompress_lz4(self.file.read(size))
        return np.frombuffer(raw, dtype=np.float32).reshape(BRICK, BRICK, BRICK)

    def read_z_slice(self, z):
        bz, lz = z // BRICK, z % BRICK
        out = np.empty((self.ni, self.nx), dtype=np.float32)
        for bi in range(self.nb_i):
            i0, i1 = bi * BRICK, min((bi + 1) * BRICK, self.ni)
            for bx in range(self.nb_x):
                x0, x1 = bx * BRICK, min((bx + 1) * BRICK, self.nx)
                brick = self.read_brick(bi, bx, bz)
                out[i0:i1, x0:x1] = brick[:i1 - i0, :x1 - x0, lz]
        return out
```

## 2. How 3D LOD (Level of Detail) Works

![How 3D Seismic LOD (Level of Detail) Works](images/sbrk_lod_pyramid.jpg)

- Each `.sbrk` file stores a **3-level mipmap brick pyramid**:
  - **LOD 0 (`1×`):** Full resolution (`100%` detail)
  - **LOD 1 (`2×`):** `2 × 2 × 2 → 1` downsampled (`8×` fewer bricks, `+12.5%` disk space)
  - **LOD 2 (`4×`):** `2 × 2 × 2 → 1` again (`64×` fewer bricks, `+1.6%` disk space)
- Zoomed-out 3D overviews read **LOD 2** for instant 60 FPS interaction (**64× less data read**), while zooming in switches seamlessly to **LOD 0** for only the bricks in view — for only **~14%** extra disk space.

For the Rust implementation, see [`crates/seis-io/src/bricked.rs`](../crates/seis-io/src/bricked.rs).
