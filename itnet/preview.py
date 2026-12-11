"""Export full-slice DWI and tensor maps with a common display orientation."""

from base64 import b64decode

import numpy as np
from PIL import Image


ERROR_RANGES = {'angular_error': 60, 'dwi_error': 0.010, 'fa_error': 0.3}

# RGB samples from the manuscript colorbars, ordered from low to high.
_PAPER_RGB = {
    'angular_error': (
        'AABSAACFAACIAACLAACOAACUAACXAACbAACeAACiAACoAACrAACvAAC1AAC4AAC7AADBAADFAADIAADMAADRAADV'
        'AADYAADeAADhAADlAADoAADtAADyAAD1AAD5AAD/AAD/AAD/AAD/AAD/AAH/AAb/AAr/AA3/ABD/ABT/ABj/ABv/'
        'AB7/ACL/ACX/ACn/AC3/ADH/ADP/ADf/AD3/AD//AEL/AEf/AEr/AE3/AFL/AFX/AFn/AFz/AF//AGP/AGb/AGr/'
        'AG//AHL/AHT/AHj/AH3/AID/AIP/AIf/AIr/AI7/AJH/AJX/AJn/AJz/AKD/AKX/AKf/AKr/AK//ALL/ALX/ALr/'
        'AL7/AMH/AMT/AMj/AMz/AM//ANL/ANf/ANr/AN3+AOH7AOX4Auf1BOvyCfDuC/PsDfbqEfvlFP7jFv/hGv/dHP/b'
        'H//XIf/VJP/TKP/PKv/MLf/JMf/GNP/DNv/BOf++PP+6P/+4Qv+1Rf+yR/+vSv+sT/+pUf+mU/+jVf+gWf+eXf+a'
        'X/+YYf+WZf+RaP+Pav+Nbv+JcP+Gc/+Ddv+Aev99fP97fv95gP92hf9yiP9viv9tjf9qkP9mk/9klv9hmf9enP9b'
        'nv9Yov9Upf9Sp/9Pq/9Mrv9Isf9Gs/9Etv9Buf89vP86v/84wv80xf8yx/8wyv8szv8p0P8m0/8k1/8g2f8d3P8b'
        '4P8X4v8V5P8T5/8Q6v8M7v8J8P0H8voE9/YB+fMA/PAA/+wA/+kA/+YA/+IA/94A/9wA/9kA/9MA/9EA/88A/8wA'
        '/8cA/8QA/8EA/74A/7kA/7cA/7QA/68A/60A/6oA/6UA/6IA/58A/50A/5oA/5UA/5MA/5AA/4sA/4gA/4YA/4EA'
        '/34A/3sA/3gA/3MA/3AA/24A/2oA/2YA/2MA/2AA/10A/1kA/1YA/1QA/08A/0wA/0oA/0UA/0IA/z8A/zsA/zgA'
        '/zUA/zIA/y4A/ysA/ygA/yUA/yEA/x4A/xsA/xcA/xMA/BAA+A0A8wkA7wYA7AMA5wAA4wAA3wAA2gAA1gAA0gAA'
        'zwAAzAAAxgAAwwAAvwAAugAAtgAAswAArwAAqQAApgAAogAAnQAAmQAAlQAAkgAAjgAAiQAAhgAANgAA'
    ),
    'dwi_error': (
        'AABWAACFAACGAACKAACOAACTAACWAACaAACfAACiAACmAACsAACvAACzAAC4AAC8AAC/AADDAADGAADMAADPAADS'
        'AADYAADbAADfAADjAADoAADsAADwAAD1AAD4AAD8AAD/AAD/AAD/AAD/AAH/AAT/AAj/AAv/ABD/ABL/ABX/ABv/'
        'AB7/ACH/ACT/ACn/ACz/ADD/ADP/ADf/ADr/AD7/AEH/AEX/AEj/AEz/AFH/AFP/AFb/AFz/AF//AGH/AGb/AGr/'
        'AG3/AHH/AHT/AHj/AHv/AH7/AIP/AIb/AIj/AI3/AJH/AJT/AJj/AJz/AJ//AKL/AKf/AKr/AK7/ALH/ALX/ALn/'
        'ALz/AL//AMT/AMb/AMn/AM//ANL/ANX/ANr/AN3+AOD8AOT5Aef1BOvyB+7wCfHuDPbqD/nnEv3lFf/iGf/eG//c'
        'Hf/ZIv/VJP/SJv/RKv/NLf/JMP/HNP/DNv/BOf++O/+8Pf+5Qv+1RP+zRv+xSv+sTf+qUP+nUv+kVv+gWf+eW/+c'
        'X/+YYf+WY/+TaP+Pa/+Mbf+Kb/+Icf+Fdv+AeP9+e/98f/94gf92g/9zh/9wiv9tjP9rj/9olP9jlv9hmP9fmv9d'
        'nv9ZoP9WpP9Tpv9Rqv9NrP9Krv9Is/9Etf9Ct/8/vP87vv85wf82xP8zx/8wyf8tzP8qz/8o0/8k1f8i1/8f3P8b'
        '3/8Y4f8W5P8T5/8P6v8N7f8K8P0H8voE9fcB+fQA/PAA/u0A/+sA/+gA/+MA/+AA/90A/9kA/9YA/9MA/9AA/8wA'
        '/8kA/8UA/8EA/74A/7sA/7cA/7QA/7EA/64A/6sA/6cA/6QA/6EA/50A/5oA/5cA/5MA/5AA/40A/4kA/4YA/4MA'
        '/4AA/30A/3gA/3YA/3MA/24A/2sA/2kA/2UA/2AA/14A/1sA/1YA/1MA/1EA/00A/0kA/0cA/0QA/0EA/zwA/zkA'
        '/zcA/zIA/y8A/y0A/ygA/yUA/yMA/x8A/xoA/xcA/xUA+xAA+A0A9QsA8QgA7QQA6AAA5QAA4QAA2wAA2AAA1QAA'
        'zwAAzAAAyAAAwwAAvwAAvAAAuAAAswAArwAAqwAAqAAAowAAnwAAnAAAlwAAkgAAjwAAiwAAhwAAdAAA'
    ),
    'fa_error': (
        'AABYAACEAACGAACKAACPAACTAACWAACaAACfAACjAACmAACsAACvAACzAAC4AAC8AAC/AADCAADGAADLAADPAADS'
        'AADYAADbAADfAADjAADoAADsAADvAAD1AAD5AAD8AAD/AAD/AAD/AAD/AAH/AAT/AAf/AAv/AA//ABL/ABX/ABv/'
        'AB//ACH/ACT/ACn/AC3/ADD/ADP/ADf/ADr/AD7/AEH/AET/AEj/AEz/AFD/AFL/AFX/AFv/AF7/AGH/AGb/AGn/'
        'AGz/AHD/AHT/AHf/AHr/AH3/AIL/AIX/AIj/AI3/AJH/AJP/AJf/AJz/AJ//AKL/AKf/AKr/AK3/ALH/ALX/ALn/'
        'ALz/AL//AMT/AMb/AMn/AM7/ANL/ANX/ANn+AN3+AOD8AOP5Aef1BOvzB+7wCfHuDPXrD/nnEvzlFf7iGP/fG//c'
        'Hf/ZIf/VJP/SJv/RKf/OLf/JMP/HMv/ENv/BOP+/O/+8Pf+5Qf+1RP+zRv+xSf+tTf+qT/+oUv+lVv+hWP+eW/+c'
        'X/+YYf+WY/+UZ/+Qav+Mbf+Kb/+Icf+Gdf+BeP9/ev98ff95gP92gv9zhv9wiv9tjP9rjv9ok/9klf9il/9gmv9d'
        'nP9aoP9Wo/9Upf9Sqf9Oq/9Lrv9Isv9Ftf9Ct/9Au/88vv85wP83w/8zxv8wyP8uy/8rzv8p0f8l1P8i1/8g2/8c'
        '3v8Z4P8X4/8U5v8Q6f8N7P8L7/4I8vsF9PgC+PUA+/EA/e4A/usA/+kA/+QA/+EA/94A/9oA/9cA/9QA/9EA/80A'
        '/8oA/8cA/8IA/8AA/70A/7gA/7QA/7IA/68A/60A/6gA/6QA/6EA/54A/5oA/5cA/5QA/5AA/40A/4oA/4YA/4MA'
        '/4AA/30A/3oA/3YA/3MA/3AA/2wA/2kA/2YA/2EA/18A/1wA/1gA/1UA/1IA/08A/0sA/0gA/0YA/0IA/z4A/zoA'
        '/zgA/zQA/zAA/y0A/ykA/yYA/yMA/yAA/xsA/xgA/xYA/hIA+Q8A9gwA8gkA7gYA6QEA5gAA4wAA3QAA2QAA1gAA'
        '0QAAzQAAyQAAxQAAwAAAvQAAugAAtAAAsQAArQAAqQAApQAAoAAAnQAAmgAAlAAAkAAAjQAAiQAAggAAPAAA'
    ),
}
ERROR_PALETTES = {name: np.frombuffer(b64decode(rgb), dtype=np.uint8).reshape(-1, 3)
                  for name, rgb in _PAPER_RGB.items()}


def save_png(path, pixels, brain):
    pixels[~brain] = 0
    Image.fromarray(np.rot90(pixels)).save(path)
    return path


def save_field_previews(out, fields, brain, slice_index):
    paths = {}
    for name, field in fields.items():
        np.savez_compressed(out / f'{name}.npz',
                            **{name: field}, mask=brain, slice_index=slice_index)
        if name in ERROR_RANGES:
            palette = ERROR_PALETTES[name]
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
