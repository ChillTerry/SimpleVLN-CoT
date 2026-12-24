"""Shared SFT image selection and messages for RL, standalone rollout and CE."""

from recipe.vln_simplevln.cot import CoTState

SYSTEM_PROMPT = "You are a visual language navigation model."
K_HISTORY = 8


def image_indices(num_frames: int) -> list[int]:
    """Uniformly sample prior observations including both ends, then append the current frame."""
    current = num_frames - 1
    if current == 0:
        return [0, 0]
    if current <= K_HISTORY:
        return list(range(num_frames))
    return [round(i * (current - 1) / (K_HISTORY - 1)) for i in range(K_HISTORY)] + [current]


def _messages(instruction: str, images: list[dict], cot: CoTState) -> list[dict]:
    content = [
        {"type": "text", "text": "History: "},
        *images[:-1],
        {"type": "text", "text": "\nCurrent: "},
        images[-1],
        {"type": "text", "text": cot.prompt(instruction)},
    ]
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def build_simplevln_messages(instruction: str, frames: list, *, cot: CoTState, decode_frame=None):
    """Return processor messages, the selected images and their absolute episode indices."""
    indices = image_indices(len(frames))
    if decode_frame is None:
        images = [frames[i] for i in indices]
    else:
        decoded = {i: decode_frame(frames[i]) for i in dict.fromkeys(indices)}
        images = [decoded[i] for i in indices]
    return _messages(instruction, [{"type": "image"} for _ in images], cot), images, indices


def build_simplevln_messages_b64(instruction: str, frames: list[str], *, cot: CoTState):
    """Return OpenAI messages and the same frame indices as the training processor."""
    indices = image_indices(len(frames))
    images = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frames[i]}"}}
        for i in indices
    ]
    return _messages(instruction, images, cot), indices
