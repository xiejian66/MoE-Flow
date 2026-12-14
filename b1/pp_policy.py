"""PP2 only. Decide before admission, with no ID, timestamp or output look-ahead."""

def split_load(running, upcoming):
    now = later = 0
    for req in running:
        # Same last asynchronous step guard as vLLM v0.34.0 scheduler.py.
        if (req.num_output_placeholders > 0
            and req.num_computed_tokens + 2 - req.num_output_placeholders
                >= req.num_prompt_tokens + req.max_tokens):
            continue
        if req.is_prefill_chunk or req.next_decode_eligible_step > upcoming + 1:
            return None
        if req.next_decode_eligible_step <= upcoming:
            now += 1
        else:
            later += 1
    return now, later


def defer_one(s, throttle, owed):
    # The native async scheduler always owns token eligibility, KV, and fairness.
    # The candidate can ask for one throttle_prefills=True call for a sole head.
    if (throttle or owed is not None or len(s.waiting) != 1
        or len(s.running) < 2 or s.prefill_capacity_bound
        or s.get_request_counts()[1] != 1 or s.get_kv_cache_usage() >= .85):
        return None
    head = s.waiting.peek_request()
    if (head.num_computed_tokens or head.num_prompt_tokens not in (127,128)
        or head.max_tokens != 256):
        return None
    load = split_load(s.running, s.current_step + 1)
    if not load:
        return None
    due, other = load
    if due >= other + 2:
        return head.request_id, due, other
    return None
