"""Read model weights and validate prepared HCP inference arrays."""
import hashlib
import inspect
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from .numerics import design, gradients


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )


def load_state(path):
    params = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        params['weights_only'] = True
    state = torch.load(str(path), **params)
    if isinstance(state, Mapping):
        for key in ('state_dict', 'model_state_dict', 'model', 'net'):
            if isinstance(state.get(key), Mapping):
                state = state[key]
                break
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f'{path}: expected a nonempty state dictionary')
    result = {}
    for name, value in state.items():
        while name.startswith('module.'):
            name = name[7:]
        if name in result or not torch.is_tensor(value):
            raise ValueError(f'{path}: invalid weight entry {name!r}')
        result[name] = value
    return result


def validate_input(data):
    image, mask, tensor = data['image'], data['mask'], data['tensor']
    b, g = gradients(data['bval'], data['bvec'])
    if mask.ndim != 3 or not mask.any() or not np.all((mask == 0) | (mask == 1)):
        raise ValueError('Expected a nonempty binary mask with shape [X,Y,Z]')
    if image.shape != mask.shape + (7,) or tensor.shape != mask.shape + (6,):
        raise ValueError(f'Input arrays are not on the same grid: {image.shape}, {mask.shape}, {tensor.shape}')
    if b.shape != (7,) or np.any(b[:6] <= 50) or b[6] > 50:
        raise ValueError('Expected six diffusion encodings followed by b0')
    if not np.allclose(np.linalg.norm(g[:6], axis=1), 1, atol=0.01):
        raise ValueError('Expected unit vectors for the six diffusion gradients')
    if np.linalg.matrix_rank(design(g[:6])) != 6:
        raise ValueError('The six gradients give a rank-deficient tensor fit')
    if not np.isfinite(image).all() or not np.isfinite(tensor).all():
        raise ValueError('The prepared input contains nonfinite values')
    return b, g
