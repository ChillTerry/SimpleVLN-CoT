"""Build SimpleVLN prompts from an instruction and sampled image history.

Standalone inference uses the environment's JPEG buffers in data URLs. The
training interface uses decoded PIL images and the model's multimodal processor.
"""
from recipe.vln_simplevln.cot import CoTState

SYSTEM_PROMPT = "You are a visual language navigation model."

PROMPT_TEMPLATE = (
    "Imagine you are a robot programmed for navigation tasks. "
    "You have been given a video of historical observations and an image of the current observation. "
    "Your assigned task is: '{}'. Analyze this series of images to decide your next move, "
    "which could involve turning left or right by a specific degree or moving forward a certain distance."
)
# eval hardcodes these two text pieces around the images:
SIMPLEVLN_INTRO = ("Imagine you are a robot programmed for navigation tasks. "
                "You have been given a video of historical observations")
SIMPLEVLN_BRIDGE = "and an image of the current observation"
K_HISTORY = 8


def simplevln_tail(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction).split("current observation", 1)[1]


def uniform_sample_with_ends(data: list, n: int) -> list:
    if n <= 1:
        return data[-1:] if data else []
    if len(data) <= n:
        return data
    idx = [round(i * (len(data) - 1) / (n - 1)) for i in range(n)]
    return [data[i] for i in idx]


def _image_indices(num_frames: int, k_history: int) -> list[int]:
    current_index = num_frames - 1
    if num_frames > 1:
        history = uniform_sample_with_ends(list(range(current_index)), k_history)
    else:
        history = [current_index]
    return history + [current_index]


def _messages(instruction: str, image_items: list[dict], cot: CoTState | None) -> list[dict]:
    intro = SIMPLEVLN_INTRO if cot is None else "History: "
    bridge = SIMPLEVLN_BRIDGE if cot is None else "\nCurrent: "
    tail = simplevln_tail(instruction) if cot is None else cot.prompt(instruction)
    content = [
        {"type": "text", "text": intro},
        *image_items[:-1],
        {"type": "text", "text": bridge},
        image_items[-1],
        {"type": "text", "text": tail},
    ]
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def build_simplevln_messages(instruction: str, pil_images: list, k_history: int = K_HISTORY, *,
                             decode_frame=None, cot: CoTState | None = None):
    """verl path: returns (messages, ordered_pil_images, image_indices).

    pil_images[-1] is the current frame and pil_images[:-1] is the history. Frames
    are PIL images, or encoded observations when decode_frame is supplied.
    Messages use {"type": "image"} markers; caller passes images to apply_chat_template.
    image_indices: positions in the original list (for buffer-based replay).
    """
    image_indices = _image_indices(len(pil_images), k_history)
    if decode_frame is None:
        images = [pil_images[i] for i in image_indices]
    else:
        decoded = {i: decode_frame(pil_images[i]) for i in dict.fromkeys(image_indices)}
        images = [decoded[i] for i in image_indices]
    messages = _messages(instruction, [{"type": "image"} for _ in images], cot)
    return messages, images, image_indices


def build_simplevln_messages_b64(instruction: str, b64_buffer: list, k_history: int = K_HISTORY):
    """b64_buffer = list of env_server JPEG base64 strings, [-1] = current frame.

    Returns OpenAI-format messages (data-URL images). Matches eval: if only the
    first frame exists, the single history slot is the current frame.
    """
    images = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_buffer[i]}"}}
        for i in _image_indices(len(b64_buffer), k_history)
    ]
    return _messages(instruction, images, None)
