"""Image-only inference prompts; reference answers never enter the prompt."""

PROMPT_VERSION = "disaster_eval_v4_mcq_option_text"


def image_context(labels: list[str]) -> str:
    if labels == ["pre-disaster image", "post-disaster image"]:
        return (
            "Image inputs:\n"
            "- Image 1 is the pre-disaster image.\n"
            "- Image 2 is the post-disaster image.\n"
            "Use both images to answer the question, with the post-disaster image as the primary evidence for "
            "post-event damage, roads, debris, flood, fire, and other visible disaster effects."
        )
    if len(labels) == 1:
        return (
            "Image input:\n"
            f"- Image 1 is the {labels[0]}.\n"
            "Use this image as the visual evidence for the question."
        )
    lines = ["Image inputs:"]
    lines.extend(f"- Image {i} is the {label}." for i, label in enumerate(labels, 1))
    lines.append("Use all provided images as visual evidence for the question.")
    return "\n".join(lines)


def build_prompt(item: dict, image_labels: list[str]) -> str:
    common = (
        "Answer the question from the image and the given definition.\n\n"
        f"{image_context(image_labels)}\n\n"
        "Output format rules:\n"
        "- Put the final answer inside exactly one <answer>...</answer> block.\n"
        "- Do not include explanations, markdown, formulas, or extra text outside the answer block.\n"
        "- If the exact value cannot be directly measured, make the best visual estimate required by the question."
    )
    answer_type = item.get("answer_type")
    if answer_type == "mcq":
        instruction = (
            "For this multiple-choice question, copy the selected option in full: the correct letter, a colon, "
            "and the complete option text exactly as defined in the question.\n"
            "Example: <answer>D: 0.75 <= value <= 1.</answer>"
        )
    elif answer_type == "yes_no":
        instruction = (
            "For this yes/no question, return exactly one word: Yes or No.\n"
            "Example: <answer>Yes</answer>"
        )
    elif answer_type == "numerical":
        instruction = (
            "For this numerical question, return exactly one valid JSON object with finite numeric value(s).\n"
            "If the question asks for a single value, use this schema: "
            '<answer>{"value": 3.2, "unit": "SI"}</answer>\n'
            "If the question asks for a vector or named ratios, return the requested numeric fields in one JSON object, "
            'for example: <answer>{"damaged": 0.2, "destroyed": 0.5, "intact": 0.1, "unit": "ratio"}</answer>\n'
            "Numeric values must be numbers, not null and not strings."
        )
    else:
        instruction = "Return the final answer inside <answer>...</answer>."
    return f"{item['question'].strip()}\n\n{common}\n\n{instruction}"
