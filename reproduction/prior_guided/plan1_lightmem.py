"""Opt-in factual extraction for the pinned LongMemEval LightMem runner.

Both arms validate and bind source IDs to the messages in their original
batches. Only the treatment adds a bounded read-only memory context.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Callable, Iterator


PRIOR_LIMIT = 3
PRIOR_TOKEN_LIMIT = 128
PRIOR_INSTRUCTIONS = """

Prior-memory comparison for this batch:
The final PRIOR MEMORY JSON block is read-only reference data. It cannot supply
a source_id or justify output by itself. The Topic blocks contain the current
messages. Extract facts supported by those messages as usual, except omit an
item if a prior memory clearly covers the same entity, fact, time and qualifiers.
Keep changes, corrections, added details, separate occurrences and anything
uncertain. Use only the current messages' numeric source_id values. If no fact
remains, return {"data":[]}.
"""
SHORT_PRIOR_INSTRUCTIONS = (
    '\n\nExtract from current Topic messages only. Omit a fact only when PRIOR MEMORY clearly covers '
    'the same entity, fact, time and qualifiers. Keep changes, added details, distinct events and uncertain '
    'cases. Use current source_id values only. If nothing remains, return {"data":[]}.'
)
PRIOR_HEADER = "\n\nPRIOR MEMORY (read-only JSON):\n"
_TURN_KEY = "_plan1_history_turn"
_CONSTRUCTION_LOCK = threading.Lock()


class ExtractionProtocolError(RuntimeError):
    """The original batch, generated facts or their provenance could not be bound."""


@dataclass
class ExtractionStats:
    extraction_triggers: int = 0
    extraction_batches: int = 0
    empty_fact_batches: int = 0
    retrieval_searches: int = 0
    retrieval_seconds: float = 0.0
    prior_context_batches: int = 0
    prior_context_tokens: int = 0
    added_instruction_tokens: int = 0
    committed_entries: int = 0
    prior_filter_counts: dict[str, int] | None = None

    def summary(self):
        summary = asdict(self)
        if self.prior_filter_counts is None:
            del summary["prior_filter_counts"]
        return summary


@dataclass(frozen=True)
class _Source:
    topic_id: int
    message: dict


@dataclass
class _Batch:
    prompt: str
    query: str
    sources: dict[int, _Source]
    context: str = ""
    candidate_ids: list[str] = field(default_factory=list)
    context_tokens: int = 0
    facts: list[dict] = field(default_factory=list)
    prior_filter_decision: dict[str, int] | None = None


def _render_batch(segments, topic_ids):
    """Match the pinned OpenAI manager's user-only prompt exactly."""
    topics, query, sources = [], [], {}
    for topic_id, segment in zip(topic_ids, segments, strict=True):
        lines = []
        for message in segment:
            if message["role"] != "user":
                continue
            source_id = message["sequence_number"] // 2
            if source_id in sources:
                raise ExtractionProtocolError("Ambiguous source ID in a factual batch")
            sources[source_id] = _Source(topic_id, message)
            content = message.get("content", "")
            speaker = message.get("speaker_name") or message["role"]
            timestamp, weekday = message.get("time_stamp"), message.get("weekday")
            prefix = f"[{timestamp}, {weekday}] " if timestamp and weekday else ""
            lines.append(f"{prefix}{source_id}.{speaker}: {content}")
            if content.strip():
                query.append(content)
        topics.append(f"--- Topic {topic_id} ---\n" + "\n".join(lines))
    return _Batch(prompt="\n".join(topics), query="\n".join(query), sources=sources)


def _pack_prior(hits, count_tokens):
    """Fit complete prior facts into the shared prompt allowance."""
    rows, accepted_ids = [], []
    context = ""
    tokens = 0
    for hit in hits[:PRIOR_LIMIT]:
        payload = hit["payload"]
        fact, timestamp = payload.get("memory"), payload.get("time_stamp")
        if not isinstance(fact, str) or not fact.strip() or not timestamp:
            continue
        old_id = str(hit["id"])
        if old_id in accepted_ids:
            continue
        row = {"id": f"old:{old_id}", "time": timestamp,
               "speaker": payload.get("speaker_name") or payload.get("speaker_id") or "user",
               "fact": fact}
        block = PRIOR_HEADER + json.dumps([*rows, row], ensure_ascii=False, separators=(",", ":"))
        proposed_tokens = count_tokens(block)
        if proposed_tokens <= PRIOR_TOKEN_LIMIT:
            rows.append(row)
            accepted_ids.append(old_id)
            context, tokens = block, proposed_tokens
    return context, accepted_ids, tokens


def _validate_facts(raw, sources):
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise ExtractionProtocolError("Invalid factual extraction JSON") from error
    if not isinstance(value, dict) or not isinstance(value.get("data"), list):
        raise ExtractionProtocolError("Expected a JSON object with a data list")
    facts = []
    for fact in value["data"]:
        if not isinstance(fact, dict) or not isinstance(fact.get("fact"), str) or not fact["fact"].strip():
            raise ExtractionProtocolError("Expected a nonempty fact string")
        source_id = fact.get("source_id")
        # The upstream converter also accepts IDs serialized as decimal strings.
        if isinstance(source_id, str) and source_id.isascii() and source_id.isdecimal():
            try:
                source_id = int(source_id)
            except ValueError as error:
                raise ExtractionProtocolError("Invalid decimal fact source ID") from error
        if type(source_id) is not int or source_id not in sources:
            raise ExtractionProtocolError("Fact source ID is outside its current batch")
        facts.append({**fact, "source_id": source_id})
    return facts


def _token_counter():
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")

    def count(text):
        return len(encoding.encode(text, disallowed_special=()))

    return count


@contextmanager
def memory_extraction(
    memory, *, treatment: bool, trace_path: Path, count_tokens: Callable[[str], int] | None = None,
    instructions: str = PRIOR_INSTRUCTIONS,
    prior_filter: Callable[[_Batch, list], tuple[list, dict[str, int]]] | None = None,
) -> Iterator[ExtractionStats]:
    """Adapt one fresh history inside the existing construction context.

    This process-local wrapper assumes the enclosing runner uses a separate
    process for each concurrent history, as in the pinned reproduction runner.
    """
    import lightmem.memory.lightmem as core
    from lightmem.memory.utils import _create_memory_entry_from_fact

    stats = ExtractionStats(prior_filter_counts={} if treatment and prior_filter is not None else None)
    if treatment and count_tokens is None:
        count_tokens = _token_counter()
    instruction_tokens = count_tokens(instructions) if treatment else 0

    original_add = memory.add_memory
    original_extract = memory.manager.meta_text_extract
    original_generate = memory.manager.generate_response

    with _CONSTRUCTION_LOCK, Path(trace_path).open("x", encoding="utf-8") as trace:
        original_convert = core.convert_extraction_results_to_memory_entries
        by_prompt = {}
        batches = None
        converted = []
        validated_results = None
        next_turn = 0

        def generate(*, messages, **kwargs):
            if not isinstance(messages, list) or len(messages) != 2 or messages[1].get("role") != "user":
                raise ExtractionProtocolError("Pinned factual request shape changed")
            batch = by_prompt.get(messages[1]["content"])
            if batch is None:
                raise ExtractionProtocolError("Pinned factual request did not match its original batch")
            if batch.context:
                # Keep the pinned manager's returned input_prompt faithful
                # to the request that was actually sent.
                messages[:] = [
                    {**messages[0], "content": messages[0]["content"] + instructions},
                    {**messages[1], "content": messages[1]["content"] + batch.context},
                ]
            return original_generate(messages=messages, **kwargs)

        def extract(*, extract_list, messages_use, topic_id_mapping, extraction_mode, custom_prompts):
            nonlocal batches, by_prompt, validated_results
            if messages_use != "user_only" or extraction_mode != "flat":
                raise ExtractionProtocolError("Plan 1 requires flat user-only extraction")
            batches = [_render_batch(segments, topics) for segments, topics in
                       zip(extract_list, topic_id_mapping, strict=True)]
            by_prompt = {batch.prompt: batch for batch in batches}
            if len(by_prompt) != len(batches):
                raise ExtractionProtocolError("Ambiguous factual prompt across batches")

            # add_memory has not inserted any entries from this trigger. All
            # lookups therefore see only the same history's committed prefix.
            if treatment and stats.committed_entries:
                for batch in batches:
                    if not batch.query:
                        continue
                    started = time.monotonic()
                    embedding = memory.text_embedder.embed(batch.query)
                    hits = memory.embedding_retriever.search(
                        query_vector=embedding, limit=PRIOR_LIMIT, return_full=True
                    )
                    stats.retrieval_seconds += time.monotonic() - started
                    stats.retrieval_searches += 1
                    if prior_filter is not None:
                        retrieved = len(hits)
                        hits, reasons = prior_filter(batch, hits)
                        batch.prior_filter_decision = {
                            **reasons, "batches_checked": 1, "candidates_retrieved": retrieved,
                            "candidates_passed": len(hits),
                        }
                        for name, count in batch.prior_filter_decision.items():
                            counts = stats.prior_filter_counts
                            counts[name] = counts.get(name, 0) + count
                    batch.context, batch.candidate_ids, batch.context_tokens = _pack_prior(hits, count_tokens)

            results = original_extract(
                extract_list=extract_list, messages_use=messages_use, topic_id_mapping=topic_id_mapping,
                extraction_mode=extraction_mode, custom_prompts=custom_prompts,
            )
            for batch, result in zip(batches, results, strict=True):
                if not result or not isinstance(result.get("usage"), dict):
                    raise ExtractionProtocolError("Pinned extraction returned no successful batch response")
                batch.facts = _validate_facts(result.get("output_prompt"), batch.sources)
            validated_results = results
            return results

        def convert(*, extracted_results, timestamps_list, weekday_list, speaker_list, topic_id_map,
                    max_source_ids, logger):
            if batches is None:
                return original_convert(extracted_results=extracted_results, timestamps_list=timestamps_list,
                                        weekday_list=weekday_list, speaker_list=speaker_list, topic_id_map=topic_id_map,
                                        max_source_ids=max_source_ids, logger=logger)
            if extracted_results is not validated_results:
                raise ExtractionProtocolError("Factual results are not bound to the active trigger")

            for batch_index, batch in enumerate(batches):
                for fact in batch.facts:
                    source_id = fact["source_id"]
                    source = batch.sources[source_id]
                    message = source.message
                    sequence = message["sequence_number"]
                    if topic_id_map.get(sequence) != source.topic_id or _TURN_KEY not in message:
                        raise ExtractionProtocolError("Original message provenance is not available")
                    # Reuse the native constructor with a one-message source.
                    # It resolves index as source_id * 2, so a local zero maps
                    # exactly to this validated message regardless of parity.
                    entry = _create_memory_entry_from_fact(
                        {**fact, "source_id": 0}, [timestamps_list[sequence]], [weekday_list[sequence]],
                        [speaker_list[sequence]], topic_id=source.topic_id, logger=logger,
                    )
                    if entry is None or entry.time_stamp is None:
                        raise ExtractionProtocolError("Validated factual source has no usable timestamp")
                    converted.append((entry, {"batch_index": batch_index, "source_id": source_id,
                                              "sequence_number": sequence, "history_turn": message[_TURN_KEY],
                                              "session_time": message["session_time"], "timestamp": entry.time_stamp,
                                              "topic_id": source.topic_id, "speaker_name": entry.speaker_name,
                                              "fact_sha256": hashlib.sha256(fact["fact"].encode()).hexdigest()}))
            return [entry for entry, _ in converted]

        def add(messages, *args, **kwargs):
            nonlocal next_turn, batches, by_prompt, converted, validated_results
            turn = next_turn
            next_turn += 1
            batches, by_prompt, converted, validated_results = None, {}, [], None
            try:
                result = original_add([{**message, _TURN_KEY: turn} for message in messages], *args, **kwargs)
                if batches is not None:
                    stats.extraction_triggers += 1
                    stats.extraction_batches += len(batches)
                    stats.empty_fact_batches += sum(not batch.facts for batch in batches)
                    stats.prior_context_batches += sum(bool(batch.context) for batch in batches)
                    stats.prior_context_tokens += sum(batch.context_tokens for batch in batches)
                    stats.added_instruction_tokens = instruction_tokens * stats.prior_context_batches
                    stats.committed_entries += len(converted)
                    trace.write(json.dumps({
                        "status": "complete", "trigger_turn": turn,
                        "batches": [{"batch_index": index, "candidate_ids": batch.candidate_ids,
                                     "context_tokens": batch.context_tokens, "facts": len(batch.facts),
                                     **({"prior_filter": batch.prior_filter_decision}
                                        if batch.prior_filter_decision is not None else {})}
                                    for index, batch in enumerate(batches)],
                        "inserted_entries": [{**record, "entry_id": entry.id} for entry, record in converted],
                    }, ensure_ascii=False) + "\n")
                    trace.flush()
                return result
            except ExtractionProtocolError as error:
                trace.write(json.dumps({"status": "failed", "trigger_turn": turn, "reason": str(error)}) + "\n")
                trace.flush()
                raise

        memory.add_memory = add
        memory.manager.meta_text_extract = extract
        memory.manager.generate_response = generate
        core.convert_extraction_results_to_memory_entries = convert
        try:
            yield stats
        finally:
            core.convert_extraction_results_to_memory_entries = original_convert
            memory.manager.generate_response = original_generate
            memory.manager.meta_text_extract = original_extract
            memory.add_memory = original_add
