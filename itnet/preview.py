"""Export full-slice DWI and tensor maps with a common display orientation."""

from pathlib import Path

import numpy as np
from PIL import Image


ERROR_RANGES = {'angular_error': 60, 'dwi_error': 0.010, 'fa_error': 0.3}


def save_png(path, pixels, brain):
    pixels[~brain] = 0
    Image.fromarray(np.rot90(pixels)).save(path)
    return path


def save_field_previews(out, fields, brain, slice_index):
    paths = {}
    with np.load(Path(__file__).with_name('error_palettes.npz'), allow_pickle=False) as palettes:
        for name, field in fields.items():
            np.savez_compressed(out / f'{name}.npz',
                                **{name: field}, mask=brain, slice_index=slice_index)
            if name in ERROR_RANGES:
                palette = palettes[name]
                levels = np.linspace(0, ERROR_RANGES[name], len(palette))
                rgb = np.stack([np.interp(field, levels, channel)
                                for channel in palette.T], axis=-1)
                pixels = np.dstack((np.rint(rgb).astype(np.uint8), brain.astype(np.uint8) * 255))
            else:
                pixels = np.rint(np.clip(field, 0, 1) * 255).astype(np.uint8)
            paths[name] = save_png(out / f'{name}.png', pixels, brain)
    return paths


def save_previews(out, dwi, fields, brain, slice_index):
    upper = np.percentile(dwi[brain], 99.5) if brain.any() else 1.0
    gray = np.rint(np.clip(dwi / (upper if upper > 0 else 1.0), 0, 1) * 255).astype(np.uint8)
    paths = {'dwi': save_png(out / 'dwi.png', gray, brain)}
    paths.update(save_field_previews(out, fields, brain, slice_index))
    return paths
