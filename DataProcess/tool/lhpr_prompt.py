"""SimpleVLN prompt for a complete LHPR-VLN navigation instruction."""

SYSTEM_PROMPT = "You are a visual language navigation model."


def build_lhpr_prompt(instruction, history_images, current_image, prior_stop_count):
    return (
        "Imagine you are a robot programmed for navigation tasks. "
        f"You have been given a video of historical observations{history_images} "
        f"and an image of the current observation{current_image}. "
        f"Your assigned task is: '{instruction}'.\n\n"
        "This task consists of multiple navigation subtasks. Complete them in the "
        'order given in the instruction. Whenever you reach the goal of a subtask, '
        'output "stop" as your entire response.\n\n'
        "If there are still subtasks left to complete, you need to predict the next action from your\n"
        "current location. When you reach the goal of the final subtask, output\n"
        '"stop" once. That stop ends the episode.\n\n'
        'Number of times you have already output "stop" in this episode: '
        f"{prior_stop_count}.\n\n"
        "Analyze this series of images to decide your next move. Move forward in "
        "increments of 25 cm and turn left or right in increments of 30 degrees. "
        "Output only the next navigation command or short command sequence."
    )
