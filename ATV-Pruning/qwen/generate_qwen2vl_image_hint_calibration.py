#!/usr/bin/env python3
"""Generate image-grounded, answer-free text hints for Qwen2-VL calibration."""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher

import numpy as np
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


IMAGE_PLACEHOLDERS = (
    "<image>",
    "<|image_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "[queried property]",
)
BENCHMARK_NAMES = ("mmbench", "mmmu", "ok-vqa", "okvqa", "mathvista")
ANSWER_LEAK_PATTERNS = (
    r"\bthe (?:correct )?answer is\b",
    r"\bchoose option\s+[a-z]\b",
    r"\bthe correct option is\b",
    r"\btherefore[, ]+(?:the answer|option)\b",
)
HINT_REASONING_MARKERS = (
    "compare",
    "contrast",
    "distinguish",
    "differentiate",
    "relate",
    "relationship",
    "trace",
    "trend",
    "pattern",
    "calculate",
    "infer",
    "determine whether",
    "check whether",
    "use this to",
    "rather than",
)
OVERLAP_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their",
    "these", "this", "those", "to", "with", "visible", "image", "carefully",
    "examine", "look", "observe", "notice", "paying", "attention",
}

GENERATION_SYSTEM_PROMPT = """\
You write high-quality study notes grounded only in a supplied image. No
benchmark question or annotated answer is provided. Do not guess a hidden
task, state a final answer, or select an option.

Produce two complementary strings:
1. "key_content": a fresh, precise restatement of the image's most important
   visible content. Mention concrete objects, labels,
   quantities, spatial relations, trends, or diagram structure that are
   actually visible. Do not merely say that the image contains a chart,
   diagram, scene, or text.
2. "understanding_hint": a non-answer hint explaining what evidence to inspect
   and how to relate it. It must add an interpretive operation--for example, a
   comparison, distinction, spatial relation, trend, calculation, or diagnostic
   cue--that is not already stated in "key_content". Do not merely repeat the
   same objects and attributes with verbs such as "look at" or "examine". It
   must stop before the final conclusion. Write the hint in one or two concise
   sentences (roughly 20--55 words): establish a useful comparison or relation
   and explain how that operation helps interpret the visible evidence without
   naming the answer. Compare only entities or groups
   that are actually visible. If you invoke an external reference condition,
   explicitly call it a reference rather than implying that it appears in the
   image. Prefer an internal comparison: contrast visibly different repeated
   objects, compare regions or plotted series, trace diagram connections, or
   relate a readable label to the element it identifies, as appropriate.

Both fields must be grounded in the image, self-contained, non-redundant, and
written in natural prose. Never invent illegible details. If a detail is
unclear, qualify it instead of guessing. Return only one valid JSON object with
exactly two plain string fields:
{"key_content":"...","understanding_hint":"..."}
Do not use Markdown fences, nested objects, arrays, citations, or benchmark
names."""

REVISION_SYSTEM_PROMPT = """\
You are a strict editor of an image-grounded study note. Check the candidate
against the supplied image. Rewrite unsupported or generic claims and remove
any final answer or option choice. Keep a concrete visual-content restatement
plus a useful reasoning hint that stops before a task-specific conclusion. The
hint must add a comparison,
distinction, relation, trend, calculation, or diagnostic cue; it must not
paraphrase the key-content field. Write the hint in one or two concise
sentences (roughly 20--55 words), supplying a comparison or relation not
already stated in the key content and explaining how to use it without naming
the final answer. Never invent a comparison group that is not visible; label
any external baseline explicitly as a reference condition.

Return only one JSON object with exactly two plain string fields:
{"key_content":"...","understanding_hint":"..."}
Do not use Markdown fences, nested objects, arrays, citations, or benchmark
names."""

SEMANTIC_REVIEW_SYSTEM_PROMPT = """\
You are a strict quality reviewer for an image-grounded study note. The source
question is supplied only to audit task-answer phrasing; it was not shown to
the note generator. Judge the candidate against the image using all of these
criteria:
1. Every claimed object, attribute, comparison group, label, quantity, and
   relation is supported by the visible image.
2. The key content describes concrete visible evidence rather than presenting
   itself as a selected option or task-specific final response. A visible object
   name remains valid even if it happens to overlap the source answer.
3. The hint teaches an interpretive operation but does not formulate a
   task-specific final response. For a yes/no question it must not affirm or
   negate the queried property.
4. The hint adds reasoning guidance rather than paraphrasing the key content.

Return only one JSON object with exactly these fields:
{"grounded":true,"answer_free":true,"non_redundant":true,"reason":"..."}
Use JSON booleans. Keep "reason" brief and do not reveal the answer."""


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--task_split_path", required=True)
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--image_folder", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--generation_seed", type=int, default=20260730)
    parser.add_argument(
        "--sample_select",
        choices=("random", "longest"),
        default="random",
    )
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--max_attempts_per_sample", type=int, default=5)
    parser.add_argument("--revision_passes", type=int, default=1)
    parser.add_argument("--min_key_tokens", type=int, default=6)
    parser.add_argument("--max_key_tokens", type=int, default=180)
    parser.add_argument("--min_hint_tokens", type=int, default=16)
    parser.add_argument("--max_hint_tokens", type=int, default=180)
    parser.add_argument("--max_focus_chars", type=int, default=3000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.nsamples <= 0:
        parser.error("--nsamples must be positive")
    if args.max_attempts_per_sample <= 0:
        parser.error("--max_attempts_per_sample must be positive")
    if args.revision_passes < 0:
        parser.error("--revision_passes must be non-negative")
    return args


def atomic_json_dump(path, value):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def sha256_json(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_json_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("generation did not contain a valid JSON object")


def normalize_text(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def content_words(text):
    return {
        word
        for word in normalize_text(text).split()
        if word not in OVERLAP_STOPWORDS and len(word) > 2
    }


def conversation_value(turn):
    return turn.get("value", turn.get("content", ""))


def conversation_role(turn):
    return turn.get("from", turn.get("role"))


def source_focus_and_answers(record):
    conversations = record.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("source row has no conversations")
    user_turns = [
        conversation_value(turn)
        for turn in conversations
        if conversation_role(turn) in ("human", "user")
    ]
    answer_turns = [
        conversation_value(turn)
        for turn in conversations
        if conversation_role(turn) in ("gpt", "assistant")
    ]
    if not user_turns:
        raise ValueError("source row has no user question")
    focus = "\n".join(value for value in user_turns if isinstance(value, str))
    for placeholder in IMAGE_PLACEHOLDERS:
        focus = focus.replace(placeholder, " ")
    focus = re.sub(r"\s+", " ", focus).strip()
    if not focus:
        focus = (
            "Identify the image's most salient concrete content and explain "
            "how its visible elements should be interpreted."
        )
    answers = [
        re.sub(r"\s+", " ", value).strip()
        for value in answer_turns
        if isinstance(value, str) and value.strip()
    ]
    resolved_options = []
    for answer in answers:
        option = answer.strip().upper().rstrip(".):")
        if option not in {"A", "B", "C", "D"}:
            continue
        match = re.search(
            rf"(?:^|\s){option}[.)]\s*(.*?)"
            rf"(?=(?:\s+[A-D][.)]\s)|$)",
            focus,
            flags=re.IGNORECASE,
        )
        if match and match.group(1).strip():
            resolved_options.append(match.group(1).strip())
    answers.extend(resolved_options)
    return focus, answers


def yes_no_target_terms(focus, answers):
    normalized_answers = {normalize_text(answer) for answer in answers}
    has_yes_no_answer = bool(
        normalized_answers & {"yes", "no", "true", "false"}
    )
    has_yes_no_options = bool(
        re.search(
            r"\b[a-d][.)]?\s*yes\b.*\b[a-d][.)]?\s*no\b",
            focus.lower(),
        )
    )
    if not (has_yes_no_answer or has_yes_no_options):
        return set()
    questions = re.findall(r"([^?]+)\?", focus)
    if not questions:
        return set()
    question = questions[-1].split("Question:")[-1]
    words = normalize_text(question).split()
    ignored = {
        "a", "an", "the", "this", "that", "these", "those", "there",
        "image", "picture", "photo", "scene", "shown", "visible",
    }
    candidates = [
        word for word in words
        if word not in ignored and len(word) >= 4
    ]
    return {candidates[-1]} if candidates else set()


def redact_terms(text, terms):
    redacted = text
    for term in sorted(terms, key=len, reverse=True):
        redacted = re.sub(
            rf"\b{re.escape(term)}\b",
            "",
            redacted,
            flags=re.IGNORECASE,
        )
    return re.sub(r"\s+", " ", redacted).strip()


def sample_source_rows(records, split, args):
    if args.task_name not in split:
        raise ValueError(
            f"Task {args.task_name!r} is missing from {args.task_split_path}."
        )
    task_range = split[args.task_name]
    if not (
            isinstance(task_range, list)
            and len(task_range) == 2
            and all(isinstance(value, int) for value in task_range)
    ):
        raise ValueError(f"Invalid task range: {task_range!r}")
    start, end = task_range
    if not 0 <= start < end <= len(records):
        raise ValueError(
            f"Task range [{start}, {end}) is invalid for {len(records)} rows."
        )
    if args.nsamples > end - start:
        raise ValueError(
            f"Requested {args.nsamples} rows from a task with {end - start} rows."
        )
    if args.sample_select == "random":
        rng = np.random.RandomState(args.sample_seed)
        indices = rng.choice(
            np.arange(start, end),
            size=args.nsamples,
            replace=False,
        )
    else:
        lengths = []
        for index in range(start, end):
            conversations = records[index].get("conversations", [])
            lengths.append(
                sum(
                    len(conversation_value(turn))
                    for turn in conversations
                    if isinstance(conversation_value(turn), str)
                )
            )
        indices = np.argsort(lengths)[-args.nsamples:] + start
    return [int(index) for index in indices]


def image_messages(image_path, system_prompt, user_prompt):
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]


def generate_text(
        model,
        processor,
        messages,
        args,
        generation_seed,
        *,
        do_sample=True,
        max_new_tokens=None,
):
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(
        text=[prompt],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    torch.manual_seed(generation_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(generation_seed)
    generation_kwargs = {
        "do_sample": do_sample,
        "max_new_tokens": max_new_tokens or args.max_new_tokens,
        "repetition_penalty": 1.05,
        "pad_token_id": processor.tokenizer.pad_token_id,
        "eos_token_id": processor.tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs.update({
            "temperature": args.temperature,
            "top_p": args.top_p,
        })
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            **generation_kwargs,
        )
    continuation = output_ids[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(
        continuation,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def semantic_review(
        model,
        processor,
        image_path,
        focus,
        candidate,
        args,
        generation_seed,
):
    review_prompt = (
        f"Focus question: {focus}\n"
        "Candidate note:\n"
        + json.dumps(candidate, ensure_ascii=False)
        + "\nReview it against the supplied image. Do not solve the question."
    )
    raw_review = generate_text(
        model,
        processor,
        image_messages(
            image_path,
            SEMANTIC_REVIEW_SYSTEM_PROMPT,
            review_prompt,
        ),
        args,
        generation_seed,
        do_sample=False,
        max_new_tokens=160,
    )
    review = extract_json_object(raw_review)
    expected = {"grounded", "answer_free", "non_redundant", "reason"}
    if set(review) != expected:
        return False, f"semantic reviewer returned fields {sorted(review)}"
    for field in ("grounded", "answer_free", "non_redundant"):
        if not isinstance(review[field], bool):
            return False, f"semantic reviewer field {field} is not boolean"
    if not isinstance(review["reason"], str):
        return False, "semantic reviewer reason is not a string"
    passed = all(
        review[field]
        for field in ("grounded", "answer_free", "non_redundant")
    )
    reason = review["reason"].strip() or "unspecified semantic review failure"
    return passed, reason


def leaks_source_answer(text, _answers):
    if any(re.search(pattern, text.lower()) for pattern in ANSWER_LEAK_PATTERNS):
        return True
    return False


def answer_bearing_conclusion(text, focus):
    focus_lower = focus.lower()
    text_lower = text.lower()
    if re.search(r"\b(?:maximum|minimum|highest|lowest)\b", focus_lower):
        conclusion_patterns = (
            r"\b(?:maximum|minimum|highest|lowest)\b"
            r"[^.!?\n]{0,100}\b(?:is|equals|occurs|lies)\b",
            r"\b(?:peak|extremum|lowest point|highest point)\b"
            r"[^.!?\n]{0,70}\b(?:at\s+[xy]\s*=|equals\s*[-+]?\d)",
            r"\b[xy]\s*=\s*[-+]?\d+(?:\.\d+)?\b"
            r"[^.!?\n]{0,70}\b(?:maximum|minimum|peak|extremum)\b",
        )
        if any(re.search(pattern, text_lower) for pattern in conclusion_patterns):
            return "states an extremum conclusion or its location"
    return None


def validate_candidate(candidate, focus, answers, tokenizer, seen, args):
    if not isinstance(candidate, dict):
        return None, "candidate is not an object"
    if set(candidate) != {"key_content", "understanding_hint"}:
        return None, f"unexpected JSON fields: {sorted(candidate)}"
    key_content = candidate["key_content"]
    hint = candidate["understanding_hint"]
    if not isinstance(key_content, str) or not isinstance(hint, str):
        return None, "both fields must be strings"
    key_content = key_content.strip()
    hint = hint.strip()
    combined = f"{key_content}\n{hint}"
    combined_lower = combined.lower()
    if any(value in combined for value in IMAGE_PLACEHOLDERS):
        return None, "contains an image placeholder"
    if any(value in combined_lower for value in BENCHMARK_NAMES):
        return None, "contains a benchmark name"
    if "http://" in combined_lower or "https://" in combined_lower:
        return None, "contains an external URL"
    if leaks_source_answer(combined, answers):
        return None, "appears to reveal the source answer"
    conclusion_reason = answer_bearing_conclusion(combined, focus)
    if conclusion_reason:
        return None, conclusion_reason
    if (
            args.task_name == "mathvista"
            and re.search(r"\d", combined)
    ):
        return None, "MathVista note contains a prohibited digit or exact value"
    forbidden_yes_no_terms = yes_no_target_terms(focus, answers)
    reused_yes_no_terms = forbidden_yes_no_terms & content_words(combined)
    if reused_yes_no_terms:
        return None, (
            "answer-free yes/no note must not reuse queried property term(s): "
            + ", ".join(sorted(reused_yes_no_terms))
        )

    key_tokens = len(
        tokenizer(key_content, add_special_tokens=False).input_ids
    )
    hint_tokens = len(tokenizer(hint, add_special_tokens=False).input_ids)
    if not args.min_key_tokens <= key_tokens <= args.max_key_tokens:
        return None, f"key_content token count is {key_tokens}"
    if not args.min_hint_tokens <= hint_tokens <= args.max_hint_tokens:
        return None, f"understanding_hint token count is {hint_tokens}"
    hint_sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", hint)
        if sentence.strip()
    ]
    if not 1 <= len(hint_sentences) <= 2:
        return None, (
            "understanding_hint must contain one or two sentences; "
            f"found {len(hint_sentences)}"
        )

    normalized_focus = normalize_text(focus)
    normalized_key = normalize_text(key_content)
    normalized_hint = normalize_text(hint)
    if normalized_key == normalized_hint:
        return None, "key content and hint are identical"
    key_words = content_words(key_content)
    hint_words = content_words(hint)
    union = key_words | hint_words
    overlap = len(key_words & hint_words) / len(union) if union else 1.0
    if overlap > 0.33:
        return None, (
            "hint repeats key content "
            f"(content-word overlap={overlap:.3f})"
        )
    if not any(marker in hint.lower() for marker in HINT_REASONING_MARKERS):
        return None, "hint lacks a comparison/relation/reasoning operation"
    if SequenceMatcher(None, normalized_focus, normalized_key).ratio() > 0.88:
        return None, "key content too closely repeats the source question"
    focus_words = content_words(focus)
    focus_key_union = focus_words | key_words
    focus_key_overlap = (
        len(focus_words & key_words) / len(focus_key_union)
        if focus_key_union
        else 1.0
    )
    if focus_key_overlap > 0.60:
        return None, (
            "key content reuses too much source-question wording "
            f"(content-word overlap={focus_key_overlap:.3f})"
        )
    dedup_key = normalize_text(combined)
    if dedup_key in seen:
        return None, "duplicate generated note"
    return {
        "key_content": key_content,
        "understanding_hint": hint,
        "key_tokens": key_tokens,
        "hint_tokens": hint_tokens,
        "dedup_key": dedup_key,
    }, None


def generation_prompt(
        focus,
        retry_feedback=None,
        yes_no_target_redacted=False,
        avoid_exact_chart_values=False,
):
    prompt = (
        "Write an image-grounded study note for this objective:\n"
        f"{focus}\n"
        "The key-content "
        "field should identify concrete visible evidence. The hint should say "
        "how to compare, distinguish, relate, trace, or calculate from that "
        "evidence while stopping before the solution. Give specific diagnostic "
        "or relational guidance and include enough explanation to be useful. "
        "The hint must use one or two concise sentences and about 20--55 words: "
        "give a concrete comparison or relation and explain how using that "
        "operation improves interpretation without stating the answer. "
        "Prefer a relation already visible in the image: compare visibly "
        "different repeated objects, regions, plotted series, diagram links, "
        "or labels and their referents, whichever applies. Only compare groups "
        "that really appear; if no internal relation is useful, identify an "
        "external baseline explicitly as a reference that is not shown. "
        "It must add new guidance, not restate the same nouns and attributes. "
        "Output only the required JSON object."
    )
    if yes_no_target_redacted:
        prompt += (
            "\nThis is a yes/no item whose target property has been redacted. "
            "Do not guess, name, affirm, negate, or replace that property with "
            "a synonymous conclusion. Describe concrete observations and the "
            "comparison procedure only."
        )
    if avoid_exact_chart_values:
        prompt += (
            "\nFor charts and plots, describe qualitative shape, trend, axes, "
            "and relative peak/trough structure. Do not use any digits, exact "
            "values, equations, or coordinate notation in either field. Use "
            "qualitative terms such as left/right, rises/falls, crest/trough, "
            "and relative height."
        )
    if retry_feedback:
        prompt += (
            "\nA previous draft was rejected for this reason: "
            f"{retry_feedback}. Correct that specific failure in the new draft."
        )
    return prompt


def main():
    args = parse_args()
    output_path = os.path.abspath(args.output_path)
    progress_path = f"{output_path}.progress.json"
    split_path = os.path.splitext(output_path)[0] + "_task_split.json"
    manifest_path = os.path.splitext(output_path)[0] + "_manifest.json"

    if os.path.exists(output_path) and not args.overwrite:
        raise FileExistsError(
            f"Output already exists; use --overwrite intentionally: {output_path}"
        )
    if args.overwrite:
        for path in (output_path, progress_path, split_path, manifest_path):
            if os.path.exists(path):
                os.remove(path)

    with open(args.data_path, "r", encoding="utf-8") as handle:
        source_records = json.load(handle)
    with open(args.task_split_path, "r", encoding="utf-8") as handle:
        task_split = json.load(handle)
    selected_indices = sample_source_rows(source_records, task_split, args)

    records = []
    if os.path.exists(progress_path):
        with open(progress_path, "r", encoding="utf-8") as handle:
            records = json.load(handle)
        expected_prefix = selected_indices[:len(records)]
        actual_prefix = [record["source_record_index"] for record in records]
        if actual_prefix != expected_prefix:
            raise ValueError(
                "Progress file does not match the current sampled source rows."
            )
        print(f"Resuming from {len(records)} accepted image hints.")

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    seen = {
        normalize_text(record["conversations"][0]["value"])
        for record in records
    }

    while len(records) < len(selected_indices):
        output_index = len(records)
        source_index = selected_indices[output_index]
        source = source_records[source_index]
        relative_image_path = source.get("image")
        if not isinstance(relative_image_path, str) or not relative_image_path:
            raise ValueError(f"Source row {source_index} has no image path.")
        image_path = os.path.abspath(
            os.path.join(args.image_folder, relative_image_path)
        )
        if not os.path.isfile(image_path):
            raise FileNotFoundError(
                f"Source row {source_index} image is missing: {image_path}"
            )
        focus, answers = source_focus_and_answers(source)
        focus = focus[:args.max_focus_chars]
        forbidden_yes_no_terms = yes_no_target_terms(focus, answers)
        answer_redaction_terms = {
            normalize_text(answer)
            for answer in answers
            if len(normalize_text(answer)) >= 3
        }
        revision_redaction_terms = (
            forbidden_yes_no_terms | answer_redaction_terms
        )
        prompt_focus = (
            "Describe the image's most important concrete visible content in "
            "fresh wording, then provide a non-concluding comparison, relation, "
            "or reading strategy that helps a viewer understand the image."
        )

        accepted = None
        rejection_reasons = []
        retry_feedback = None
        for attempt in range(args.max_attempts_per_sample):
            generation_seed = (
                args.generation_seed
                + output_index * 1009
                + attempt * 9176
            )
            raw = generate_text(
                model,
                processor,
                    image_messages(
                        image_path,
                        GENERATION_SYSTEM_PROMPT,
                        generation_prompt(
                            prompt_focus,
                            redact_terms(
                                retry_feedback,
                                revision_redaction_terms,
                            ) if retry_feedback else None,
                            bool(forbidden_yes_no_terms),
                            args.task_name == "mathvista",
                        ),
                ),
                args,
                generation_seed,
            )
            try:
                candidate = extract_json_object(raw)
                validated, reason = validate_candidate(
                    candidate,
                    focus,
                    answers,
                    processor.tokenizer,
                    seen,
                    args,
                )
                if validated is not None:
                    review_passed, review_reason = semantic_review(
                        model,
                        processor,
                        image_path,
                        focus,
                        candidate,
                        args,
                        generation_seed + 800_000,
                    )
                    if not review_passed:
                        validated = None
                        reason = f"semantic review: {review_reason}"
                for revision_index in range(args.revision_passes):
                    if validated is not None:
                        break
                    revision_seed = (
                        generation_seed + 500_000 + revision_index
                    )
                    revision_prompt = (
                        f"Image-description objective: {prompt_focus}\n"
                        "Candidate note:\n"
                        + redact_terms(
                            json.dumps(candidate, ensure_ascii=False),
                            revision_redaction_terms,
                        )
                        + "\nThe candidate failed validation because: "
                        + redact_terms(reason, revision_redaction_terms)
                        + "."
                        + "\nReturn a corrected, image-grounded, answer-free "
                        "note. The understanding hint must use one or two "
                        "concise sentences and roughly 20--55 words. It must add a "
                        "comparison or relation beyond the key content and "
                        "explain how to use that operation, without naming the "
                        "answer."
                    )
                    if forbidden_yes_no_terms:
                        revision_prompt += (
                            "\nThe yes/no target property is redacted. Do not "
                            "guess, name, affirm, negate, or replace it with a "
                            "synonymous conclusion."
                        )
                    if args.task_name == "mathvista":
                        revision_prompt += (
                            "\nDescribe plots only in qualitative language. Do "
                            "not use any digits, exact values, equations, or "
                            "coordinate notation in either field."
                        )
                    revised = generate_text(
                        model,
                        processor,
                        image_messages(
                            image_path,
                            REVISION_SYSTEM_PROMPT,
                            revision_prompt,
                        ),
                        args,
                        revision_seed,
                    )
                    candidate = extract_json_object(revised)
                    validated, reason = validate_candidate(
                        candidate,
                        focus,
                        answers,
                        processor.tokenizer,
                        seen,
                        args,
                    )
                    if validated is not None:
                        review_passed, review_reason = semantic_review(
                            model,
                            processor,
                            image_path,
                            focus,
                            candidate,
                            args,
                            revision_seed + 800_000,
                        )
                        if not review_passed:
                            validated = None
                            reason = f"semantic review: {review_reason}"
            except (ValueError, json.JSONDecodeError) as error:
                validated, reason = None, str(error)
                candidate = None
            if validated is not None:
                accepted = validated
                break
            rejection_reasons.append(reason)
            retry_feedback = reason
            print(
                f"[source row {source_index} attempt {attempt + 1}] rejected: "
                f"{reason}; candidate={repr(candidate)[:1200]}"
            )
        if accepted is None:
            raise RuntimeError(
                f"Could not generate hint for source row {source_index}: "
                f"{rejection_reasons}"
            )

        seen.add(accepted.pop("dedup_key"))
        study_note = (
            f"Key visual content: {accepted['key_content']}\n"
            f"Understanding hint: {accepted['understanding_hint']}"
        )
        record = {
            "id": (
                f"qwen2vl-image-hint-{args.task_name}-"
                f"{source_index:06d}"
            ),
            "source_task": args.task_name,
            "source_record_index": source_index,
            "source_record_id": source.get("id"),
            "source_image": relative_image_path,
            "source_image_sha256": sha256_file(image_path),
            "source_focus_sha256": hashlib.sha256(
                focus.encode("utf-8")
            ).hexdigest(),
            "generation_seed": generation_seed,
            "key_tokens": accepted["key_tokens"],
            "hint_tokens": accepted["hint_tokens"],
            "key_content": accepted["key_content"],
            "understanding_hint": accepted["understanding_hint"],
            "conversations": [{"from": "human", "value": study_note}],
        }
        records.append(record)
        atomic_json_dump(progress_path, records)
        print(
            f"[{len(records):03d}/{len(selected_indices)}] source row "
            f"{source_index}: {record['key_tokens']}+{record['hint_tokens']} tokens"
        )

    atomic_json_dump(output_path, records)
    atomic_json_dump(split_path, {"self_generated": [0, len(records)]})
    atomic_json_dump(
        manifest_path,
        {
            "schema_version": 17,
            "generator": (
                "dense Qwen2-VL image-grounded key-content restatement plus "
                "answer-free understanding hint with semantic review and "
                "validation-guided revision"
            ),
            "model_path": os.path.abspath(args.model_path),
            "source_data_path": os.path.abspath(args.data_path),
            "source_task_split_path": os.path.abspath(args.task_split_path),
            "source_task": args.task_name,
            "image_folder": os.path.abspath(args.image_folder),
            "output_path": output_path,
            "sample_count": len(records),
            "sample_seed": args.sample_seed,
            "generation_seed": args.generation_seed,
            "sample_select": args.sample_select,
            "selected_source_indices": selected_indices,
            "selected_source_rows_sha256": sha256_json(
                [source_records[index] for index in selected_indices]
            ),
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "revision_passes": args.revision_passes,
            "semantic_review_passes": 1,
            "prompt_sha256": hashlib.sha256(
                (
                    GENERATION_SYSTEM_PROMPT
                    + REVISION_SYSTEM_PROMPT
                    + SEMANTIC_REVIEW_SYSTEM_PROMPT
                ).encode("utf-8")
            ).hexdigest(),
            "content_sha256": sha256_json(records),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    if os.path.exists(progress_path):
        os.remove(progress_path)
    print(f"Wrote image-grounded hint data: {output_path}")
    print(f"Wrote task split:               {split_path}")
    print(f"Wrote manifest:                 {manifest_path}")


if __name__ == "__main__":
    main()
