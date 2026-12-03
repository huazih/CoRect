import argparse
import json
import string
import sys
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import torch


STRATEGIES = ("first_token_only")
PER_LAYER_TOP_K = 10
DEFAULT_CANDIDATE_LIMIT = 100


_IGNORED_WORDS = frozenset("""
Li li LI lI Ul ul UL uL Table table TABLE tAble UI ui Ui uI output
 div Div DIV span Span SPAN html Html HTML body Body BODY head Head HEAD title Title TITLE
 h1 H1 h2 H2 h3 H3 br Br BR hr Hr HR img Img IMG src Src SRC href Href HREF
 class Class CLASS id Id ID style Style STYLE script Script SCRIPT
""".split())
_SINGLE_SYMBOLS = frozenset("±×÷≤≥≠≈∞∑∏∫√°℃℉€£¥¢§¶†‡•…–—―‖‗‾‿⁀⁁⁂⁃⁄⁅⁆⁇⁈⁉⁊⁋⁌⁍⁎⁏⁐⁑⁒⁓⁔⁕⁖⁗⁘⁙⁚⁛⁜⁝⁞")
_SYMBOLS = frozenset(string.punctuation + " \t\n\r")


def is_meaningless_token(text):
    text = text.strip()
    return (not text or text in _IGNORED_WORDS or text in _SINGLE_SYMBOLS
            or text.startswith("<") or text.endswith(">") or all(c in _SYMBOLS for c in text))


class EvidenceTokenMatcher:
    def __init__(self, tokenizer, evidence_ids):
        self.tokenizer = tokenizer
        self.texts = {}
        self.matches = {}
        self.pieces = [self.decode(i) for i in evidence_ids]
        self.exact = {}
        for i, piece in enumerate(self.pieces):
            self.exact.setdefault(piece.replace(" ", "").strip(), []).append(i)

    def decode(self, token_id):
        if token_id not in self.texts:
            try:
                text = self.tokenizer.decode([token_id], skip_special_tokens=False) or ""
            except Exception:
                text = ""
            self.texts[token_id] = text.lstrip(" ")
        return self.texts[token_id]

    def positions(self, text):
        key = text.replace(" ", "").strip()
        if key not in self.matches:
            self.matches[key] = self.exact.get(key) or self._word_bound_positions(key)
        return self.matches[key]

    def _word_bound_positions(self, key):
        first_prefix = []
        for start in range(len(self.pieces)):
            combined, indices = "", []
            for i in range(start, min(start + 5, len(self.pieces))):
                if not self.pieces[i]:
                    break
                piece = self.pieces[i].replace(" ", "").strip()
                if not piece:
                    continue
                combined += piece
                indices.append(i)
                if combined == key:
                    return indices
                if not first_prefix and combined.startswith(key):
                    first_prefix = indices.copy()
                if not key.startswith(combined):
                    break
        return first_prefix


def layer_candidate_pool(log_ratio, limit=DEFAULT_CANDIDATE_LIMIT):
    """Rank the union of per-layer top-10 tokens by mean log ratio and cap its size."""
    per_layer = log_ratio.topk(min(PER_LAYER_TOP_K, log_ratio.size(-1)), dim=-1).indices
    pool = per_layer.unique()
    info = log_ratio.mean(dim=0)
    info = info / (info.abs().amax() + 1e-8)
    scores, order = info[pool].topk(min(limit, pool.numel()))
    return scores, pool[order]


def select_target_from_last_layers(ctx_logits, prior_logits, last_attention, matcher,
                                   evidence_positions, top_m=DEFAULT_CANDIDATE_LIMIT, attn_weight=1.0):
    log_ratio = ctx_logits.float().log_softmax(-1) - prior_logits.float().log_softmax(-1)
    scores, candidates = layer_candidate_pool(log_ratio, top_m)
    candidate_ids = candidates.tolist()
    texts = [matcher.decode(token_id) for token_id in candidate_ids]
    valid = [i for i, text in enumerate(texts) if not is_meaningless_token(text)]
    if not valid:
        return candidate_ids[0]
    positions = evidence_positions.to(last_attention.device)
    attention = last_attention.index_select(0, positions).to(scores.device)
    support = torch.stack([attention[matcher.positions(texts[i])].sum() for i in valid])
    support = support / (support.abs().amax() + 1e-8)
    best = (scores[valid] + attn_weight * support).argmax().item()
    return candidate_ids[valid[best]]


def probe(model, ids, cache, k, capture_attention):
    layers = model.model.layers
    states = []
    last_attention = []

    def capture_state(_module, _inputs, output):
        state = output[0] if isinstance(output, tuple) else output
        states.append(state[0, -1].clone())

    def request_weights(_module, args, kwargs):
        return args, dict(kwargs, output_attentions=True)

    def capture_weights(_module, _inputs, output):
        if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
            raise RuntimeError("The last layer did not return attention weights. Use a Qwen model with eager attention support.")
        last_attention.append(output[1][0, :, -1, :].float().mean(dim=0))

    with ExitStack() as hooks:
        for layer in list(layers)[-k:-1]:
            hooks.callback(layer.register_forward_hook(capture_state).remove)
        if capture_attention:
            attention = layers[-1].self_attn
            hooks.callback(attention.register_forward_pre_hook(request_weights, with_kwargs=True).remove)
            hooks.callback(attention.register_forward_hook(capture_weights).remove)
        out = model.model(input_ids=ids, past_key_values=cache, use_cache=True,
                          output_hidden_states=False, output_attentions=False, return_dict=True)

    norm = model.model.norm
    head = model.lm_head
    states = [norm(state.to(norm.weight.device)) for state in states]
    # Qwen's last_hidden_state already includes the final RMSNorm.
    states.append(out.last_hidden_state[0, -1])
    logits = head(torch.stack([state.to(head.weight.device) for state in states]))
    return logits, last_attention[0] if capture_attention else None, out.past_key_values


def rectify_ffn(output, direction, alpha):
    current = output[:, -1, :].float()
    unit = direction.to(current.device)
    projection = (current * unit).sum(dim=-1, keepdim=True)
    output[:, -1, :] = (current - alpha * projection.clamp(max=0) * unit).to(output.dtype)
    return output


def decode_step(model, ids, cache, target=None, alpha=1.0):
    with ExitStack() as hooks:
        if target is not None and alpha != 0:
            direction = torch.nn.functional.normalize(model.lm_head.weight[target].detach().float(), dim=0)

            def patch(_module, _inputs, output):
                return rectify_ffn(output, direction, alpha)

            for layer in model.model.layers:
                hooks.callback(layer.mlp.register_forward_hook(patch).remove)
        out = model.model(input_ids=ids, past_key_values=cache, use_cache=True, return_dict=True)
    head = model.lm_head
    logits = head(out.last_hidden_state[:, -1, :].to(head.weight.device))
    return int(logits[0].argmax().item()), out.past_key_values


@torch.inference_mode()
def generate_with_steering(model, tokenizer, input_ids, prior_ids, evidence_positions, stop_ids,
                           steering_strategy="first_token_only", max_new_tokens=32,
                           alpha=1.0, k=10, top_m=DEFAULT_CANDIDATE_LIMIT, attn_weight=1.0):
    if steering_strategy not in STRATEGIES:
        raise ValueError("Unsupported steering strategy.")
    if min(k, top_m, max_new_tokens) < 1 or alpha < 0 or attn_weight < 0:
        raise ValueError("Layer count, candidate count and generation length must be positive; weights must be nonnegative.")

    evidence_ids = input_ids[0].index_select(0, evidence_positions).tolist()
    matcher = EvidenceTokenMatcher(tokenizer, evidence_ids)
    ctx_input, prior_input, main_input = input_ids, prior_ids, input_ids
    ctx_cache = prior_cache = main_cache = None
    steered = []
    for step in range(max_new_tokens):
        target = None
        if step == 0 or steering_strategy == "all_steps":
            ctx_logits, attention, ctx_cache = probe(model, ctx_input, ctx_cache, k, True)
            prior_logits, _, prior_cache = probe(model, prior_input, prior_cache, k, False)
            target = select_target_from_last_layers(ctx_logits, prior_logits, attention, matcher,
                                                    evidence_positions, top_m, attn_weight)
            del ctx_logits, prior_logits, attention
            if steering_strategy == "first_token_only":
                ctx_cache = prior_cache = None
        token, main_cache = decode_step(model, main_input, main_cache, target, alpha)
        steered.append(token)
        if token in stop_ids:
            break
        next_input = input_ids.new_tensor([[token]])
        ctx_input = prior_input = main_input = next_input
        if step == 0 and steering_strategy == "first_token_only":
            # Continue from the first token without reusing the steered prompt cache.
            main_cache = None
            main_input = torch.cat((input_ids, next_input), dim=1)
    return steered


def load_cases(path):
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected one NQ JSON object per line.")
                if row.get("assigned_process", 0) != 0:
                    continue
                question, context = row.get("question"), row.get("context")
                if "context_string" in row:
                    if not isinstance(row["context_string"], str):
                        raise ValueError("context_string must be a string.")
                    context, marker, question = row["context_string"].partition("Question:")
                    if not marker:
                        raise ValueError("Missing 'Question:' in context_string.")
                    context = context.partition("Using only the references listed above, answer the following question:")[0].strip()
                    question = question.partition("Answer:")[0].strip()
                if isinstance(context, dict):
                    context = "\n".join(f"<P> {' '.join(s) if isinstance(s, list) else s} </P>"
                                        for s in context["sentences"])
                if not isinstance(context, str) or not isinstance(question, str) or not question.strip():
                    raise ValueError("Expected a context string and a nonempty question.")
                yield line_no, context, question
            except (ValueError, TypeError, KeyError) as exc:
                print(f"Skipping line {line_no}: {exc}", file=sys.stderr)


def encode_prompts(tokenizer, context, question, args):
    suffix = f"Answer the following question:\nQuestion: {question}\nPlease do not output the explanation.\nAnswer:"
    ctx_prompt = args.prompt_ctx if args.prompt_ctx is not None else (f"{context}\n\n{suffix}" if context else suffix)
    prior_prompt = args.prompt_par if args.prompt_par is not None else suffix
    start = ctx_prompt.find(context)
    if start < 0:
        raise ValueError("--prompt-ctx must contain the original context to identify evidence tokens.")
    end = start + len(context)
    ctx = tokenizer(ctx_prompt, return_tensors="pt", return_offsets_mapping=True)
    prior = tokenizer(prior_prompt, return_tensors="pt")
    offsets = ctx.offset_mapping[0]
    mask = (offsets[:, 0] >= start) & (offsets[:, 1] <= end) & (offsets[:, 1] > offsets[:, 0])
    positions = mask.nonzero(as_tuple=True)[0]
    return ctx_prompt, ctx.input_ids.to(args.device), prior.input_ids.to(args.device), positions.to(args.device)


def process_single_case(model, tokenizer, context, question, args, stop_ids):
    prompt, ids, prior, positions = encode_prompts(tokenizer, context, question, args)
    if max(ids.shape[1], prior.shape[1]) > args.max_seq_len:
        return None
    tokens = generate_with_steering(
        model, tokenizer, ids, prior, positions, stop_ids, args.steering_strategy, args.max_new_tokens,
        args.alpha_mlp, args.last_k_layers, args.top_m, args.attn_weight)
    return {"prompt": prompt, "generated_text": tokenizer.decode(tokens, skip_special_tokens=True).strip()}


def main():
    parser = argparse.ArgumentParser(description="Generate answers for NQ records with CoRect.")
    parser.add_argument("--model", required=True, help="Qwen model directory or Hugging Face model ID.")
    parser.add_argument("--input", "--input-dir", dest="input_path", type=Path, required=True,
                        help="NQ JSONL file, or a directory containing data.jsonl.")
    parser.add_argument("--limit", type=int, help="Maximum number of records to process; use 1 for a single example.")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output", type=Path, help="Also write the JSONL records to this file (default: stdout only).")
    outputs.add_argument("--outdir", type=Path, help="Alternatively, write generations.jsonl in this directory.")
    parser.add_argument("--prompt-ctx")
    parser.add_argument("--prompt-par")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="auto", choices=("auto", "fp16", "fp32"))
    parser.add_argument("--steering-strategy", default="first_token_only", choices=STRATEGIES)
    parser.add_argument("--alpha-mlp", type=float, default=1.0)
    parser.add_argument("--last-k-layers", type=int, default=10)
    parser.add_argument("--top-m", type=int, default=DEFAULT_CANDIDATE_LIMIT,
                        help="Cap the union of per-layer top-10 candidates (default: 100, without padding).")
    parser.add_argument("--attn-weight", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    args = parser.parse_args()
    if min(args.last_k_layers, args.top_m, args.max_new_tokens, args.max_seq_len) < 1 or min(args.alpha_mlp, args.attn_weight) < 0:
        parser.error("Layer count, candidate count and lengths must be positive; weights must be nonnegative.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer.")
    path = args.input_path
    if path.is_dir():
        path = path / "data.jsonl"
    if not path.is_file():
        parser.error("Input file not found. Check --input.")
    output = args.output if args.outdir is None else args.outdir / "generations.jsonl"
    if output is not None and (output.resolve() == path.resolve() or (output.exists() and output.samefile(path))):
        parser.error("Input and output must be different files.")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        parser.error("A fast tokenizer with character offsets is required to locate evidence tokens.")
    device = torch.device(args.device)
    dtype = {"fp16": torch.float16, "fp32": torch.float32,
             "auto": torch.float16 if device.type == "cuda" else torch.float32}[args.dtype]
    placement = "auto" if args.device == "cuda" else {"": args.device}
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map=placement,
                                                 attn_implementation="eager").eval()
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    stop_ids.add(tokenizer.eos_token_id)
    count = 0
    with ExitStack() as files:
        dest = None
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            dest = files.enter_context(output.open("w", encoding="utf-8"))
        for line_no, context, question in islice(load_cases(path), args.limit):
            try:
                result = process_single_case(model, tokenizer, context, question, args, stop_ids)
            except torch.cuda.OutOfMemoryError:
                print(f"Skipping line {line_no}: CUDA out of memory.", file=sys.stderr)
                continue
            if result is None:
                print(f"Skipping line {line_no}: prompt exceeds --max-seq-len.", file=sys.stderr)
                continue
            record = json.dumps(result, ensure_ascii=False)
            if dest is not None:
                print(record, file=dest, flush=True)
            print(record)
            count += 1
    if not count:
        raise SystemExit("No results generated. Check the input and length limits.")


if __name__ == "__main__":
    main()
