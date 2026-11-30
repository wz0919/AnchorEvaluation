from pathlib import Path

from PIL import Image


def read_frames(path, indices, expected_frames=49):
    import av

    indices = set(indices)
    if not indices or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Frame indices must be nonnegative integers")
    result = {}
    count = 0
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            count += 1
            if index in indices:
                result[index] = frame.to_image().convert("RGB")
    if count != expected_frames:
        raise ValueError(f"{path}: expected {expected_frames} decoded frames, found {count}; no automatic retiming")
    if set(result) != indices:
        raise ValueError(f"{path}: missing frames {sorted(indices - set(result))}")
    return result


def image(path):
    with Image.open(Path(path)) as im:
        return im.convert("RGB")
