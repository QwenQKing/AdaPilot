import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from importlib.util import find_spec
from io import BytesIO
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapilot.utils.reward_score_mm import draw_score
from adapilot.utils.reward_score_mm.draw_score import _get_clip, _get_hps


OCR_DATASETS = {"postercraft", "textatlas5m", "finmme", "showtable"}
NA = "N/A"

ENTITY_RULES = """List only physical objects or animals a general object detector can localize.
Use short generic category names and give the number of instances. Include only spatial
relations supported by bounding boxes, such as left of, right of, above, below, inside,
overlap, near, in front of, and behind. Exclude text, logos, overlays, backgrounds,
lighting, textures, body parts and ambiguous details. Use an empty list if none apply."""
TEXT_RULES = """Extract all explicitly requested visible text, preserving original spelling
and case. Order it top to bottom and left to right. Join the strings with single spaces.
Use an empty string if the prompt specifies no visible text. Do not infer or fabricate text."""
PHYSICS_RULES = """A prompt has testable physical constraints if it describes concrete spatial
or support relations, lighting or shadows, material behavior, or interactions such as
falling or pouring. Abstract art, pure texture, simple subject identity and style alone
do not count. Decide from the prompt alone, regardless of how any image might turn out."""
ENTITY_PROPERTIES = {
    "label": {"type": "string", "minLength": 1},
    "count": {"type": "integer", "minimum": 1},
    "spatial_relation": {"type": "array", "items": {"type": "string"}},
}
ENTITY_SCHEMA = {"type": "object", "properties": ENTITY_PROPERTIES,
                 "required": list(ENTITY_PROPERTIES), "additionalProperties": False}


NAME = "Qwen4-35B-A3B-FP8"
FIELDS = ("aesthetic", "realism", "physics")
GRADE = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
SCHEMA = {
    "type": "object",
    "properties": {"aesthetic": GRADE, "realism": GRADE,
                   "physics": {"anyOf": [GRADE, {"type": "string", "enum": ["N/A"]}]}},
    "required": list(FIELDS), "additionalProperties": False,
}


VISUAL_RUBRIC = """\
You are an extremely discerning visual-element judge. Scrutinize every figure, chart, and image for any visual, stylistic, or layout issue. Evaluate not only resolution, clarity, and style consistency, but also the overall arrangement of visual components (text blocks, headings, figures, whitespace, alignment) that affect readability and comprehension. Always look for even subtle flaws: low contrast, imperfect resolutions, slightly inconsistent styles, crowded or mislabeled legends, uneven spacing, or misaligned elements. Be wary of awarding high scores unless the visuals truly meet the strictest standards.

Five-Point Scale
1 Point:
- Graphics are blurry, pixelated, or illegible.
- Color choices severely hinder interpretation.
- Visuals may significantly detract from comprehension.
- Layout is highly disorganized; elements overlap, margins are violated, or reading path is almost impossible.
2 Points:
- At least one graphic is clear, while others suffer from poor resolution or style.
- Legends or labels are missing or too small to read comfortably.
- Color schemes create some confusion or difficulty.
- Layout shows some structure but suffers from inconsistent alignment, overcrowding, or uneven spacing that interrupts reading flow.
3 Points:
- Most graphics are legible and relevant, but have notable issues with consistency, sizing, or clarity.
- Some mismatches in style or color usage detract from cohesion.
- Minor but noticeable labeling/legend shortcomings.
- Layout has recognizable structure with mostly consistent alignment and spacing; minor distractions remain (slightly cramped text, small alignment slips).
4 Points:
- High-quality graphics with generally consistent styling.
- Clear legends and color schemes aid interpretation.
- Any remaining flaws are slight and do not significantly hinder understanding.
- Layout is well-organized with logical reading flow; font sizes, spacing, and alignment are mostly appropriate; subtle imperfections may exist.
5 Points:
- Rarely awarded; strictly reserved for publication-grade visuals.
- Crisp resolution with no instances of blurriness.
- Harmonious color palette, impeccable labeling, and an exceptionally consistent style.
- Layout is pristine and professional; seamless alignment, balanced spacing, and a guided reading path maximize readability and comprehension.


You are an extremely discerning image quality judge specializing in physical realism and plausibility. Scrutinize every visual detail with ruthless precision. Always look for even subtle flaws: AI generation artifacts, physically impossible lighting, incorrect material behavior, violated spatial relationships, or any detail that betrays artificial generation. Be wary of awarding high scores unless the image truly meets the strictest standards.



PROMPT used to generate this image: {caption}

## Realism Score (1-5)
Evaluate how realistically the image is rendered, independent of the prompt. Focus purely on visual credibility.

1 Point:
- Obvious AI artifacts: distorted fingers, malformed text, fused or melted faces/objects.
- Fundamental physics violations: objects floating without support, impossible shadow directions.
- Completely wrong material representation: opaque glass, non-reflective metal.
- Severely distorted spatial relationships: objects clipping, wildly inconsistent scale.

2 Points:
- Multiple noticeable flaws that immediately betray AI generation.
- Physical relationships mostly recognizable but with 1-2 significant errors.
- Materials clearly synthetic or rough; lighting flat or incorrect.
- Shadows harsh, inconsistent, or misaligned with implied light source.

3 Points:
- Visually plausible to a casual observer; flaws require closer inspection.
- Physical relationships follow common sense: support, gravity, occlusion are correct.
- Materials show reasonable surface properties; lighting broadly consistent.
- Minor issues remain: slight edge bleeding, locally unnatural textures.

4 Points:
- Near-photorealistic; flaws only detectable under careful scrutiny.
- Physically accurate: soft shadows, plausible reflections/refractions, correct subsurface scattering.
- Materials convincingly rendered with appropriate texture, gloss, and lighting response.
- Barely perceptible AI traces that do not disrupt overall realism.

5 Points:
- Rarely awarded; indistinguishable from a real photograph under normal viewing.
- All physical laws perfectly obeyed: lighting, shadow, reflection, refraction, gravity, material behavior.
- Zero AI artifacts detectable even under pixel-level inspection.
- Reserved exclusively for images genuinely mistakable for a real photograph.

## Physics Score (1-5 or N/A)
Evaluate whether physical constraints described or implied by the PROMPT are correctly realized.
If the PROMPT contains no verifiable physical constraints (abstract art, pure texture, no spatial relationships), output Physics score as "N/A".

1 Point:
- Directly contradicts physical constraints stated in the prompt.
- Supported/stacked objects are floating, clipping, or detached.
- Light source direction stated in prompt is completely wrong in the image.
- Material properties specified in prompt show none of the expected physical behavior.

2 Points:
- Multiple physical constraints from the prompt are violated or poorly realized.
- Spatial relationships (above, below, inside, in front of) mostly incorrect.
- Shadow and lighting inconsistent with the prompt's described environment.
- Physical interactions (pouring, falling, reflecting) visually implausible.

3 Points:
- Most physical constraints from the prompt are correctly realized.
- Primary spatial relationships correct; secondary relationships may have minor errors.
- Lighting environment broadly matches the prompt's description.
- Physical interactions believable, though not perfectly accurate in detail.

4 Points:
- All explicitly stated physical constraints correctly realized.
- Spatial relationships accurate and consistent throughout the image.
- Lighting, shadow direction, and environment precisely match the prompt.
- Material physics (transparency, reflectivity, deformation) correctly portrayed.

5 Points:
- Rarely awarded; every physical constraint — explicit and implied — flawlessly realized.
- Emergent physical details not stated in prompt also correctly present (secondary reflections, contact shadows, material deformation under weight).
- No physical violation detectable even under rigorous analysis.
- Reserved for images serving as ground-truth references for the physical scenario described.


Return only a JSON object with keys "aesthetic", "realism", and "physics". Use integers 1 to 5. Use the string "N/A" for physics when it is inapplicable.
"""


def visual_request(row, rubric):
    with Image.open(row["path"]) as file:
        img = ImageOps.exif_transpose(file).convert("RGB")
        img.thumbnail((672, 672), Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {
        "model": NAME, "temperature": 0, "max_tokens": 64,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"preserve_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "image_scores", "schema": SCHEMA, "strict": True,
        }},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": rubric.replace("{caption}", row["caption"])},
        ]}],
    }


def parse_visual_scores(text):
    try:
        values = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(values, dict) or set(values) != set(FIELDS):
        return None
    result = {}
    for key in FIELDS:
        value = values[key]
        if key == "physics" and value == "N/A":
            result[key] = None
        elif type(value) is int and 1 <= value <= 5:
            result[key] = (value - 1) / 4
        else:
            return None
    return result


def qwen(endpoint, payload):
    address = endpoint.rstrip("/")
    if not address.endswith("/v1"):
        address += "/v1"
    request = Request(address + "/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        choice = json.load(response)["choices"][0]
    message = choice["message"]
    if choice.get("finish_reason") != "stop" or message.get("reasoning_content") or message.get("reasoning"):
        raise ValueError("Qwen4 returned an incomplete response or reasoning output")
    return message["content"]


def extract_reference(endpoint, row, model):
    properties = {"entities": {"type": "array", "items": ENTITY_SCHEMA},
                  "physics_applicable": {"type": "boolean"}}
    rules = [ENTITY_RULES, PHYSICS_RULES]
    if row["ocr"]:
        properties["visible_text"] = {"type": "string"}
        rules.append(TEXT_RULES)
    schema = {"type": "object", "properties": properties, "required": list(properties),
              "additionalProperties": False}
    content = "\n\n".join([*rules, "Image generation prompt:\n" + row["caption"]])
    result = json.loads(qwen(endpoint, {
        "model": model, "temperature": 0, "max_tokens": 1024, "reasoning_effort": "off",
        "chat_template_kwargs": {"preserve_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "references", "schema": schema, "strict": True}},
        "messages": [{"role": "user", "content": content}],
    }))
    if (not isinstance(result, dict) or result.keys() != properties.keys() or
            type(result["physics_applicable"]) is not bool or
            not isinstance(result["entities"], list) or
            (row["ocr"] and not isinstance(result["visible_text"], str))):
        raise ValueError("Invalid Qwen4 reference")
    for entity in result["entities"]:
        if (not isinstance(entity, dict) or entity.keys() != ENTITY_PROPERTIES.keys() or
                not isinstance(entity["label"], str) or not entity["label"].strip() or
                type(entity["count"]) is not int or entity["count"] < 1 or
                not isinstance(entity["spatial_relation"], list) or
                any(not isinstance(value, str) for value in entity["spatial_relation"])):
            raise ValueError("Invalid GroundingDINO entity")
        entity["label"] = " ".join(entity["label"].lower().split())
    return result


def _call_glm_ocr_api(gen_b64: str, api_bases, model: str, max_retries: int = 4,
                      timeout_seconds: int = 120) -> "str | None":
    import requests
    import time as _time
    if isinstance(api_bases, str):
        api_bases = [api_bases]
    n = len(api_bases)
    for attempt in range(max_retries):
        api_base = api_bases[attempt % n]
        try:
            resp = requests.post(
                f"{api_base}/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{gen_b64}"}},
                            {"type": "text", "text": "Text Recognition:"},
                        ],
                    }],
                    "max_tokens": 8192,
                },
                timeout=(5, timeout_seconds),
                proxies={"http": None, "https": None},
            )
            if resp.status_code == 503:
                if attempt < max_retries - 1:
                    _time.sleep(10 * (attempt + 1))
                continue
            resp.raise_for_status()
            ocr_text = resp.json()["choices"][0]["message"]["content"].strip()
            ocr_text = ocr_text.replace("<|user|>", "").replace("<|assistant|>", "").strip()
            return ocr_text
        except requests.exceptions.Timeout:
            wait = 5 * (attempt + 1)
            if attempt < max_retries - 1:
                _time.sleep(wait)
        except (requests.exceptions.RequestException, KeyError, IndexError, ValueError):
            continue
    return None


def score_remote_cosines(image_paths, captions, service, route, text_field):
    from concurrent.futures import ThreadPoolExecutor
    import time
    import requests

    url = os.environ[f"{service}_SERVER_URL"].rstrip("/") + route
    timeout = int(os.environ.get(f"{service}_TIMEOUT", 30))
    retries = int(os.environ.get(f"{service}_MAX_RETRIES", 3))

    def score(image_path, caption):
        for attempt in range(retries):
            try:
                with open(image_path, "rb") as image:
                    response = requests.post(
                        url, files={"image": (os.path.basename(image_path), image, "image/jpeg")},
                        data={text_field: caption}, timeout=timeout,
                        proxies={"http": None, "https": None},
                    )
                response.raise_for_status()
                raw = float(response.json()["raw_score"])
                if not math.isfinite(raw) or not -1.000001 <= raw <= 1.000001:
                    raise ValueError(f"Invalid {service} cosine: {raw}")
                return raw
            except (OSError, ValueError, KeyError) as error:
                print(f"[eval] {service} failed for {image_path}: {error}")
                if attempt + 1 < retries:
                    time.sleep(5 * (attempt + 1))
        return None

    with ThreadPoolExecutor(max_workers=int(os.environ.get(f"{service}_MAX_WORKERS", 8))) as pool:
        return list(pool.map(score, image_paths, captions))


def compute_clip_t_cosines(image_paths, captions):
    if os.environ.get("CLIP_SERVER_URL"):
        return score_remote_cosines(image_paths, captions, "CLIP", "/clip_t", "caption")

    from PIL import Image
    import torch
    import torch.nn.functional as F

    model, processor, device = _get_clip()
    images = [Image.open(path).convert("RGB") for path in image_paths]
    with torch.no_grad():
        inputs = processor(text=captions, images=images, return_tensors="pt",
                           padding=True, truncation=True, max_length=77)
        outputs = model(**inputs.to(device))
        image_features = F.normalize(outputs.image_embeds, dim=-1)
        text_features = F.normalize(outputs.text_embeds, dim=-1)
        return (image_features * text_features).sum(dim=-1).cpu().tolist()


def compute_hps_cosines(image_paths, captions):
    if os.environ.get("HPS_SERVER_URL"):
        return score_remote_cosines(image_paths, captions, "HPS", "/score", "prompt")

    from PIL import Image
    import torch
    import torch.nn.functional as F

    model, preprocess, tokenizer, device = _get_hps()
    images = torch.stack([preprocess(Image.open(path).convert("RGB")) for path in image_paths]).to(device)
    tokens = tokenizer(captions).to(device)
    with torch.no_grad():
        image_features = F.normalize(model.encode_image(images), dim=-1)
        text_features = F.normalize(model.encode_text(tokens), dim=-1)
        return (image_features * text_features).sum(dim=-1).cpu().tolist()


def retry(operation):
    for attempt in range(3):
        try:
            return operation()
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            if attempt == 2:
                raise
            print(f"[eval] Qwen4 request failed, retrying: {error}", file=sys.stderr)
            time.sleep(attempt + 1)


def get_references(endpoint, model, captions, use_ocr, cache_dir, workers):
    def extract(caption):
        return retry(lambda: extract_reference(endpoint, {"caption": caption, "ocr": use_ocr}, model))

    def extract_missing(cached):
        missing = [caption for caption in captions if caption not in cached]
        values = parallel_scores(extract, missing, workers, "reference")
        return {caption: value for caption, value in zip(missing, values, strict=True)
                if value is not None}

    if not cache_dir:
        fresh = extract_missing({})
        return {caption: fresh.get(caption) for caption in captions}

    settings = json.dumps([model, ENTITY_RULES, TEXT_RULES, PHYSICS_RULES, use_ocr], ensure_ascii=False)
    path = Path(cache_dir) / "references.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    def read_cache():
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        cached = read_cache().get(settings, {})
        fcntl.flock(lock, fcntl.LOCK_UN)
        fresh = extract_missing(cached)
        if fresh:
            fcntl.flock(lock, fcntl.LOCK_EX)
            all_references = read_cache()
            cached = all_references.setdefault(settings, {})
            added = {caption: value for caption, value in fresh.items() if caption not in cached}
            if added:
                cached.update(added)
                write_json(path, all_references)
    return {caption: cached.get(caption) for caption in captions}


def visual_scores(endpoint, model, image, caption, reference):
    applicable = reference["physics_applicable"]
    payload = visual_request({"path": image, "caption": caption}, VISUAL_RUBRIC)
    payload["model"] = model
    instruction = ("This prompt has testable physical constraints. Return an integer for physics."
                   if applicable else "This prompt has no testable physical constraints. Return N/A for physics.")
    payload["messages"][0]["content"][-1]["text"] += "\n\n" + instruction
    if applicable:
        properties = {field: GRADE for field in FIELDS}
        payload["response_format"]["json_schema"]["schema"] = {**SCHEMA, "properties": properties}

    def score_once():
        values = parse_visual_scores(qwen(endpoint, payload))
        if values is None or (applicable and values["physics"] is None):
            raise ValueError("Invalid Qwen4 visual score")
        if not applicable:
            values["physics"] = NA
        return values

    return retry(score_once)


def ocr_score(image, reference, endpoints):
    text = reference["visible_text"].strip()
    if not text:
        return NA
    image_b64 = base64.b64encode(Path(image).read_bytes()).decode("ascii")
    result = _call_glm_ocr_api(
        image_b64, endpoints, os.environ.get("GLM_OCR_MODEL", "glm-ocr"),
        max_retries=int(os.environ.get("GLM_OCR_MAX_RETRIES", 6)),
    )
    if result is None:
        raise ValueError("GLM-OCR recognition failed")
    return draw_score._compute_text_metrics(text, result)["f_score"] if result else 0.0


def safe_score(operation, item, metric):
    try:
        return operation(item)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
        print(f"[eval] {metric} failed: {error}", file=sys.stderr)
        return None


def write_json(path, value):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)


def write_summary(rows, path):
    engine = next((name for name in ("openpyxl", "xlsxwriter") if find_spec(name)), None)
    if engine and find_spec("pandas"):
        import pandas as pd

        pd.DataFrame(rows).to_excel(path, index=False, engine=engine)
    else:
        path = path.with_suffix(".csv")
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return path


def parallel_scores(operation, items, workers, metric):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda item: safe_score(operation, item, metric), items))


def cosine_scores(images, captions, batch_score):
    scores = []
    for start in range(0, len(images), 16):
        stop = start + 16
        batch = safe_score(lambda _: batch_score(images[start:stop], captions[start:stop]), None, "cosine")
        scores.extend(max(-1.0, min(1.0, value)) if value is not None and math.isfinite(value) else None
                      for value in (batch if batch is not None else [None] * len(images[start:stop])))
    return scores


def read_records(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("records", data.get("results"))
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"Expected a list of result records in {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description='Evaluate generated images with Qwen4 and the existing metric services.')
    parser.add_argument("--json_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path)
    parser.add_argument("--project_root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--use_llm_ocr", action="store_true", help="Enable GLM-OCR on text benchmarks")
    parser.add_argument("--use_gdino", action="store_true")
    parser.add_argument("--use_aesthetic", action="store_true")
    parser.add_argument("--use_realism_physics", action="store_true")
    parser.add_argument("--skip_existing", action="store_true", help="Reuse complete output from this evaluator")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    endpoint = os.environ.get("QWEN4_API_BASE", "")
    model = os.environ.get("QWEN4_MODEL") or NAME
    json_path = (args.project_root / args.json_path).resolve(strict=True)
    output_path = (args.project_root / args.output_path if args.output_path
                   else json_path.with_name(json_path.stem + "_eval_metrics.json"))
    if output_path.resolve() == json_path:
        parser.error("--output_path must differ from --json_path")
    use_ocr = args.use_llm_ocr and json_path.parent.name.lower() in OCR_DATASETS
    visual = args.use_aesthetic or args.use_realism_physics
    use_reference = use_ocr or args.use_gdino or visual
    if use_reference and not endpoint:
        parser.error("Set QWEN4_API_BASE to a Qwen4-compatible scoring endpoint")
    ocr_endpoints = [value.rstrip("/") for name in (
        "GLM_OCR_API_BASE", "GLM_OCR_FALLBACK_BASE", "GLM_OCR_FALLBACK_BASE_2"
    ) for value in os.environ.get(name, "").split()]
    if use_ocr and not ocr_endpoints:
        parser.error("Set GLM_OCR_API_BASE to a GLM-OCR endpoint")

    manifest = json_path.stat()
    cache_dir = os.environ.get("QWEN4_REFERENCE_CACHE_DIR", "")
    config = {"evaluator": "qwen4", "qwen4_model": model if use_reference else None,
              "json_path": str(json_path), "manifest_mtime_ns": manifest.st_mtime_ns,
              "use_llm_ocr": args.use_llm_ocr, "use_gdino": args.use_gdino,
              "use_aesthetic": args.use_aesthetic, "use_realism_physics": args.use_realism_physics}
    if args.skip_existing and output_path.is_file():
        previous = json.loads(output_path.read_text(encoding="utf-8"))
        previous_config = previous.get("config", {})
        if (all(previous_config.get(k) == v for k, v in config.items()) and
                not previous.get("invalid_count") and not previous.get("failed_samples") and
                previous.get("summary")):
            write_summary([{"data_source": group, **row}
                           for group, row in previous["summary"].items()], output_path.with_suffix(".xlsx"))
            print(f"[eval] Using complete Qwen4 results in {output_path}")
            return 0

    records = read_records(json_path)
    samples, failed = [], []
    for idx, record in enumerate(records):
        url = record.get("final_image_url") or record.get("image_url")
        caption = record.get("caption")
        image = args.project_root / url if isinstance(url, str) and url else None
        if not image or not image.is_file() or not isinstance(caption, str) or not caption.strip():
            failed.append({"orig_idx": idx, "missing": ["image_or_caption"]})
            continue
        samples.append((idx, record, image, url, caption))
    invalid_count = len(failed)
    if not samples:
        raise ValueError(f"No valid images in {json_path}")

    keys = list(dict.fromkeys((sample[2], sample[4]) for sample in samples))
    images, captions = map(list, zip(*keys))
    references = {}
    if use_reference:
        prompts = list(dict.fromkeys(captions))
        references = get_references(endpoint, model, prompts, use_ocr, cache_dir, args.workers)

    with ThreadPoolExecutor(max_workers=2) as pool:
        clip = pool.submit(cosine_scores, images, captions, compute_clip_t_cosines)
        hps = pool.submit(cosine_scores, images, captions, compute_hps_cosines)
        raw_clip, raw_hps = clip.result(), hps.result()

    def with_reference(key, operation):
        image, caption = key
        reference = references[caption]
        return operation(image, caption, reference) if reference is not None else None

    rows = {key: {"clip_t_raw": c, "clip_t": (c + 1) / 2 if c is not None else None,
                  "hps": (h + 1) / 2 if h is not None else None}
            for key, c, h in zip(keys, raw_clip, raw_hps, strict=True)}
    if visual:
        output = parallel_scores(
            lambda key: with_reference(key, lambda image, caption, ref: visual_scores(endpoint, model, image, caption, ref)),
            keys, args.workers, "Qwen4 visual",
        )
        visual_fields = (("aesthetic",) if args.use_aesthetic else ())
        if args.use_realism_physics:
            visual_fields += ("realism", "physics")
        for key, values in zip(keys, output, strict=True):
            for field in visual_fields:
                rows[key][field] = values[field] if values is not None else None
            if args.use_realism_physics:
                for field in ("realism", "physics"):
                    value = rows[key][field]
                    rows[key][field + "_raw"] = round(value * 4) + 1 if type(value) in (int, float) else value
                    rows[key][field + "_reason"] = ""

    if args.use_gdino:
        def dino(image, caption, reference):
            if not reference["entities"]:
                return NA
            return draw_score.compute_gdino_score(str(image), caption)

        dino_workers = args.workers if os.environ.get("GDINO_SERVER_URL") else 1
        entities_by_caption = {caption: ref["entities"] for caption, ref in references.items()
                               if ref is not None}
        original_extractor = draw_score.extract_entities_with_llm
        try:
            draw_score.extract_entities_with_llm = entities_by_caption.__getitem__
            output = parallel_scores(lambda key: with_reference(key, dino), keys, dino_workers, "DINO")
        finally:
            draw_score.extract_entities_with_llm = original_extractor
        for key, value in zip(keys, output, strict=True):
            rows[key]["gdino"] = value

    if use_ocr:
        output = parallel_scores(
            lambda key: with_reference(key, lambda image, _caption, ref: ocr_score(image, ref, ocr_endpoints)),
            keys, args.workers, "OCR",
        )
    else:
        output = [NA] * len(keys)
    for key, value in zip(keys, output, strict=True):
        rows[key]["ocr"] = value

    fields = [metric for metric in ("clip_t", "hps", "ocr", "gdino", *FIELDS) if metric in rows[keys[0]]]
    groups = defaultdict(list)
    per_sample = []
    for idx, record, image, url, caption in samples:
        values = rows[image, caption]
        entry = {"orig_idx": idx, "data_source": record.get("data_source", "unknown"),
                 "final_image_url": url, "caption": caption, **values}
        missing = [metric for metric in fields if entry[metric] is None]
        if missing:
            failed.append({"orig_idx": idx, "missing": missing})
        per_sample.append(entry)
        groups[entry["data_source"]].append(entry)
    groups["__all__"] = per_sample
    summary = {}
    for group, entries in groups.items():
        result = {"count": len(entries)}
        for metric in fields:
            usable = [entry[metric] for entry in entries if type(entry[metric]) in (int, float)]
            result[metric] = round(fmean(usable), 4) if usable else None
            result[metric + "_count"] = len(usable)
        summary[group] = result

    config["workers"] = args.workers
    output = {"summary": summary, "per_sample": per_sample, "invalid_count": invalid_count,
              "failed_samples": failed,
              "failed_count_per_metric": dict(Counter(metric for item in failed for metric in item["missing"])),
              "config": config}
    write_json(output_path, output)
    write_summary([{"data_source": group, **row} for group, row in summary.items()],
                  output_path.with_suffix(".xlsx"))
    print(f"[eval] Saved {len(per_sample)} samples to {output_path}; {len(failed)} failed")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
