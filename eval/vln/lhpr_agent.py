"""Multi-goal LHPR policies, isolated from the R2R/RxR protocol."""

import random
import re

from PIL import Image

from eval import NavigationAgent, encode_image_base64, prompt


class LHPR_Agent(NavigationAgent):
    """The separate multi-goal benchmark uses 30-degree turns and intermediate STOPs."""

    def __init__(self, base_url, model_name, forward_distance, turn_angle, *, policy_format, on_model_output=None):
        sft = policy_format == "lhpr_sft"
        super().__init__(base_url, model_name, max_completion_tokens=256 if sft else 512,
                         temperature=0.0 if sft else 0.3, top_p=1.0 if sft else 0.95,
                         on_model_output=on_model_output, trust_env=False)
        self.forward_distance = forward_distance
        self.turn_angle = turn_angle
        self.policy_format = policy_format
        self.reset()

    def extract_multi_result(self, output):
        return [self.extract_result(command) for command in output.split(", ")]

    def extract_result(self, output):
        output_match = re.search(r"<answer>(.*?)</answer>", output)
        output = output_match.group(1).strip() if output_match else output.strip()
        output = output.lower()
        if "stop" in output:
            return 0, None
        if "forward" in output:
            match = re.search(r"-?\d+", output)
            return 1, float(match.group()) if match else self.forward_distance
        if "left" in output:
            match = re.search(r"-?\d+", output)
            return 2, float(match.group()) if match else self.turn_angle
        if "right" in output:
            match = re.search(r"-?\d+", output)
            return 3, float(match.group()) if match else self.turn_angle
        return None, None

    def user_content(self, instruction, prior_stop_count=0):
        indices = prompt.image_indices(len(self.rgb_list))
        current = self.rgb_list[-1]
        history = [self.rgb_list[i] for i in indices[:-1]]
        if self.policy_format == "lhpr_sft":
            from DataProcess.tool.lhpr_prompt import build_lhpr_prompt

            text = build_lhpr_prompt(instruction, "<image>", "<image>", prior_stop_count)
            prefix, current_label, suffix = text.split("<image>", 2)
        else:
            prefix = ("Imagine you are a robot programmed for navigation tasks. "
                      "You have been given a video of historical observations")
            current_label = " and an image of the current observation"
            suffix = (f". Your assigned task is: '{instruction}'. Analyze this series of images to decide your next move, "
                      "which could involve turning left or right by a specific degree or moving forward a certain distance.")
        content = [
            {"type": "text", "text": prefix},
            *(image for _, image in history),
            {"type": "text", "text": current_label},
            current[1],
            {"type": "text", "text": suffix},
        ]
        return content, [*(index for index, _ in history), current[0]]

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

    def queue_actions(self, navigation):
        if self.policy_format == "lhpr_sft":
            actions = self.lhpr_actions(navigation)
            self.pending_action_list.extend(actions or [(random.randint(1, 3), "fallback")])
            return
        commands = self.extract_multi_result(navigation)
        limit = 2
        if len(commands) >= 3 and commands[2][0] == 0:
            limit = 3
        for action_id, numeric in commands[:limit]:
            if action_id == 0:
                self.pending_action_list.append((action_id, "model"))
            elif action_id is not None:
                unit = self.forward_distance if action_id == 1 else self.turn_angle
                steps = numeric / unit
                repeats = round(steps)
                if action_id in (2, 3) and steps == 0.5:
                    repeats = 1
                self.pending_action_list.extend([(action_id, "model")] * min(3, repeats))
            if action_id is None or not self.pending_action_list:
                self.pending_action_list.append((random.randint(1, 3), "fallback"))

    def reset(self):
        self.pending_action_list = []
        self.rgb_list = []
        self.frame_index = -1

    def act(self, observations, info, episode_id):
        rgb = observations["rgb"]
        rgb_ = Image.fromarray(rgb.astype('uint8')).convert('RGB')
        # Cache encoded frames for policies that sample from the whole episode.
        self.frame_index += 1
        self.rgb_list.append((self.frame_index, {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encode_image_base64(rgb_)}"},
        }))
        if self.policy_format == "legacy" and len(self.rgb_list) > 200:
            self.rgb_list = self.rgb_list[1:]

        if not self.pending_action_list:
            instruction = observations["instruction"]["text"]
            if self.policy_format == "lhpr_sft":
                content, frame_indices = self.user_content(instruction, info["prior_stop_count"])
            else:
                content, frame_indices = self.user_content(instruction)
            response, finish_reason = self.predict_inference([
                {"role": "system", "content": [{"type": "text", "text": prompt.SYSTEM_PROMPT}]},
                {"role": "user", "content": content},
            ])
            if self.on_model_output is not None:
                self.on_model_output(frame_indices, response, finish_reason, distance=info["distance_to_goal"],
                                     goal_index=info.get("goal_index"))
            self.queue_actions(re.sub(r"<think>.*?</think>", "", response or "", flags=re.DOTALL).strip())

        action_id, self.action_source = self.pending_action_list.pop(0)
        return {"action": action_id}
