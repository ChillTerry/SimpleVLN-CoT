"""Multi-goal simplevln_lhpr policy, isolated from the R2R/RxR protocol."""

import random
import re

from PIL import Image

import policy_config
from eval import NavigationAgent, encode_image_base64


class LHPR_Agent(NavigationAgent):
    """The separate multi-goal benchmark uses 30-degree turns and intermediate STOPs."""

    def __init__(self, base_url, model_name, forward_distance, turn_angle, *, on_model_output=None):
        super().__init__(base_url, model_name, max_completion_tokens=policy_config.DEFAULT_MAX_COMPLETION_TOKENS,
                         temperature=policy_config.TEMPERATURE, top_p=policy_config.TOP_P,
                         on_model_output=on_model_output, trust_env=False)
        self.forward_distance = forward_distance
        self.turn_angle = turn_angle
        self.reset()

    def build_messages(self, instruction, prior_stop_count):
        from DataProcess.tool.convert_common import uniform_sample_with_ends
        from DataProcess.tool.lhpr_prompt import SYSTEM_PROMPT, build_lhpr_prompt

        current = self.rgb_list[-1]
        history = uniform_sample_with_ends(self.rgb_list[:-1], policy_config.MAX_HISTORY_IMAGES) or [current]
        text = build_lhpr_prompt(instruction, "<image>", "<image>", prior_stop_count)
        prefix, current_label, suffix = text.split("<image>", 2)
        content = [
            {"type": "text", "text": prefix},
            *(image for _, image in history),
            {"type": "text", "text": current_label},
            current[1],
            {"type": "text", "text": suffix},
        ]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]
        return messages, [*(index for index, _ in history), current[0]]

    def lhpr_actions(self, navigation):
        navigation = navigation.strip().lower()
        if navigation == "stop":
            return [(0, "model")]
        actions = []
        action_units = {
            "forward": (1, self.forward_distance, "cm"),
            "turn left": (2, self.turn_angle, "degree"),
            "turn right": (3, self.turn_angle, "degree"),
        }
        for command in navigation.split(","):
            match = re.fullmatch(r"(forward|turn left|turn right) (\d+) (cm|degrees?)", command.strip())
            if not match:
                return []
            name, amount, unit = match.groups()
            action, scale, required_unit = action_units[name]
            repeats, remainder = divmod(int(amount), scale)
            if unit.rstrip("s") != required_unit or remainder or not 1 <= repeats <= 3 - len(actions):
                return []
            actions.extend([(action, "model")] * repeats)
        return actions

    def reset(self):
        self.pending_action_list = []
        self.rgb_list = []
        self.frame_index = -1

    def act(self, observations, info, episode_id):
        rgb = observations["rgb"]
        image = Image.fromarray(rgb.astype("uint8")).convert("RGB")
        # Resize only the policy input, keeping the original render for video.
        image = image.resize((policy_config.LHPR_INPUT_SIZE,) * 2, Image.Resampling.BICUBIC)
        encoding = policy_config.LHPR_ENCODING
        data = encode_image_base64(image, encoding)
        self.frame_index += 1
        self.rgb_list.append((self.frame_index, {
            "type": "image_url",
            "image_url": {"url": f"data:image/{encoding};base64,{data}"},
        }))
        if len(self.rgb_list) > policy_config.LHPR_HISTORY_WINDOW:
            del self.rgb_list[0]

        if not self.pending_action_list:
            instruction = observations["instruction"]["text"]
            messages, frame_indices = self.build_messages(instruction, info["prior_stop_count"])
            response, finish_reason = self.predict_inference(messages)
            if self.on_model_output is not None:
                self.on_model_output(frame_indices, response, finish_reason, distance=info["distance_to_goal"],
                                     goal_index=info.get("goal_index"))
            navigation = re.sub(r"<think>.*?</think>", "", response or "", flags=re.DOTALL)
            self.pending_action_list = self.lhpr_actions(navigation) or [(random.randint(1, 3), "fallback")]

        action_id, self.action_source = self.pending_action_list.pop(0)
        return {"action": action_id}
