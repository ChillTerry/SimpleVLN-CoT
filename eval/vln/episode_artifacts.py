"""Write optional navigation videos and decision traces for completed trials."""

from contextlib import suppress
import json
import math
import os
from pathlib import Path
import subprocess
from urllib.parse import quote


def add_artifact_args(parser):
    parser.add_argument("--save-video", "--save_vedio", action="store_true",
                        help="save episode MP4s under video/eval")
    parser.add_argument("--save-metadata", action="store_true",
                        default=os.environ.get("SAVE_METADATA", "1") != "0",
                        help="save episode JSON under metadata (default on, set SAVE_METADATA=0 to disable)")


def json_number(value):
    if value is None or isinstance(value, int):
        return value
    value = float(value)
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return None if math.isnan(value) else value


class EpisodeArtifacts:
    def __init__(self, result_path, *, save_video, save_metadata):
        self.save_video = save_video
        self.save_metadata = save_metadata
        self._root = Path(result_path)
        self._video_dir = self._root / "video" / "eval"
        self._metadata_dir = self._root / "metadata"
        self._encoder = None
        self._video_tmp = None
        self._json_tmp = None

    def start(self, episode_id, instruction, trial_id=0, trial_total=1, *, subdirectory="", **context):
        stem = quote(str(episode_id), safe="")
        if trial_total > 1:
            stem = f"{stem}_{trial_id}"
        self._video_name = Path(subdirectory) / f"{stem}.mp4"
        self._json_name = Path(subdirectory) / f"{stem}.json"
        # Only unfinished trials reach here. Remove artifacts from an attempt
        # that did not commit its result, including formats disabled on the retry.
        for outcome in ("success", "failure"):
            json_path = self._metadata_dir / outcome / self._json_name
            json_path.unlink(missing_ok=True)
            json_path.with_name(f".{json_path.name}.tmp").unlink(missing_ok=True)
            (self._video_dir / outcome / self._video_name).unlink(missing_ok=True)
        video_tmp = self._video_dir / ".pending" / self._video_name
        video_tmp.unlink(missing_ok=True)
        self._instruction = instruction
        if self.save_video:
            self._video_tmp = video_tmp
            self._video_tmp.parent.mkdir(parents=True, exist_ok=True)
        if self.save_metadata:
            self._trace = {
                "schema_version": 1, **context, "episode_id": str(episode_id),
                "trial_id": trial_id, "trial_total": trial_total,
                "instruction": instruction, "outputs": [],
            }

    def write_frame(self, rgb, map_info=None):
        if map_info is None:
            frame = rgb[..., :3].copy(order="C")
        else:
            frame = _render_frame(rgb, map_info, self._instruction)
        if self._encoder is None:
            from imageio_ffmpeg import get_ffmpeg_exe

            height, width = frame.shape[:2]
            self._encoder = subprocess.Popen(
                [
                    get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pixel_format", "rgb24",
                    "-video_size", f"{width}x{height}", "-framerate", "1", "-i", "pipe:0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "25", "-threads", "1",
                    self._video_tmp,
                ],
                stdin=subprocess.PIPE,
            )
        self._encoder.stdin.write(memoryview(frame))

    def record_output(self, frame_indices, model_output, finish_reason, *, distance, goal_index=None,
                      command_count=None):
        decision = {
            "current_frame_index": frame_indices[-1],
            "input_frame_indices": frame_indices,
            "model_output": model_output,
            "finish_reason": finish_reason,
            "distance_to_goal_m": json_number(distance),
            "executed_actions": [],
        }
        if goal_index is not None:
            decision["goal_index"] = goal_index
        if command_count is not None:
            decision.update(command_count=command_count, executed_command_indices=[],
                            ignored_command_count=command_count)
        self._trace["outputs"].append(decision)

    def record_action(self, frame_index, action_id, source, distance, *, goal_index=None, command_index=None):
        step = {
            "frame_index": frame_index,
            "action": ("stop", "forward", "turn left", "turn right")[action_id],
            "source": source,
            "distance_to_goal_m": json_number(distance),
        }
        if goal_index is not None:
            step["goal_index"] = goal_index
        decision = self._trace["outputs"][-1]
        if command_index is not None:
            indices = decision["executed_command_indices"]
            indices.append(command_index)
            decision["ignored_command_count"] = decision["command_count"] - len(set(indices))
        decision["executed_actions"].append(step)

    def finish(self, success, termination_reason, metrics, **details):
        outcome = "success" if float(success) > 0 else "failure"
        video_path = None
        if self.save_video:
            self._encoder.stdin.close()
            returncode = self._encoder.wait()
            self._encoder = None
            if returncode != 0:
                raise RuntimeError(f"FFmpeg exited with code {returncode} while encoding {self._video_name}")
            video_path = self._video_dir / outcome / self._video_name
            video_path.parent.mkdir(parents=True, exist_ok=True)
            self._video_tmp.replace(video_path)
            self._video_tmp = None

        if self.save_metadata:
            self._trace.update(termination_reason=termination_reason,
                               metrics={name: json_number(value) for name, value in metrics.items()}, **details)
            if video_path is not None:
                self._trace["video_path"] = video_path.relative_to(self._root).as_posix()
            destination = self._metadata_dir / outcome / self._json_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            self._json_tmp = destination.with_name(f".{destination.name}.tmp")
            self._json_tmp.write_text(json.dumps(self._trace, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                      encoding="utf-8")
            self._json_tmp.replace(destination)
            self._json_tmp = None

    def close(self):
        if self._encoder is not None:
            self._encoder.kill()
            self._encoder.wait()
            with suppress(BrokenPipeError):
                self._encoder.stdin.close()
            self._encoder = None
        for path in (self._video_tmp, self._json_tmp):
            if path is not None:
                path.unlink(missing_ok=True)
        self._video_tmp = self._json_tmp = None


def _render_frame(rgb, map_info, instruction):
    import cv2
    import numpy as np
    from habitat.utils.visualizations import maps

    height, width = rgb.shape[:2]
    topdown = maps.colorize_topdown_map(map_info["map"], map_info["fog_of_war_mask"], 0.75)
    maps.draw_agent(
        topdown, map_info["agent_map_coord"][0], map_info["agent_angle"][0],
        agent_radius_px=min(topdown.shape[:2]) // 24,
    )
    if topdown.shape[0] > topdown.shape[1]:
        topdown = np.rot90(topdown)

    # Match RLinf's side-by-side views and instruction panel, aligned for H.264.
    panel_height = max(64, int(height * 0.22))
    padded_height = ((height + panel_height + 15) // 16) * 16
    padded_width = ((2 * width + 15) // 16) * 16
    frame = np.full((padded_height, padded_width, 3), 255, dtype=np.uint8)
    frame[:height, :width] = rgb[:, :, :3]
    frame[:height, width:2 * width] = cv2.resize(topdown, (width, height), interpolation=cv2.INTER_LINEAR)
    _draw_instruction(frame[height:height + panel_height, :2 * width], instruction)
    return frame


def _draw_instruction(panel, instruction):
    import cv2

    text = " ".join(instruction.split())
    if not text:
        return
    if text.isupper():
        text = text.capitalize()

    font = cv2.FONT_HERSHEY_SIMPLEX
    margin = max(8, panel.shape[1] // 100)
    max_width = panel.shape[1] - 2 * margin

    def text_width(line):
        return cv2.getTextSize(line, font, scale, 1)[0][0]

    for scale in (0.55, 0.48, 0.42, 0.36):
        line_height = cv2.getTextSize("Ag", font, scale, 1)[0][1] + 6
        max_lines = max(1, (panel.shape[0] - 2 * margin) // line_height)
        lines = []
        line = ""
        for word in text.split():
            candidate = f"{line} {word}" if line else word
            if line and text_width(candidate) > max_width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
        if len(lines) <= max_lines and all(text_width(line) <= max_width for line in lines):
            break

    for index, line in enumerate(lines[:max_lines], start=1):
        if text_width(line) > max_width or (index == max_lines and len(lines) > max_lines):
            while line and text_width(line + "...") > max_width:
                line = line[:-1]
            line += "..."
        cv2.putText(
            panel, line, (margin, margin + index * line_height), font, scale,
            (0, 0, 0), 1, cv2.LINE_AA,
        )
