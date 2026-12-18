"""Single-request GB10 timing. Run with no other requests to the server."""
import argparse
import json
import os
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
import uuid

URL = 'http://127.0.0.1:' + os.getenv('PORT', '8888')
KEYS = {32768: '蓝鲸-7249', 523900: '松树-3892', 1047500: '海星-7426'}
QUESTION = '\n请用中文详细撰写一份关于这些运行记录的数据分析报告，至少800字。'


def generate(n, writing):
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    tok = Tekkenizer.from_file(Path(os.getenv('MODEL_DIR', 'model')) / 'tekken.json')
    if n < 32768:
        text = ''.join(f'第{i}条运行记录，温度为{20+i%17}摄氏度，能耗为{i%54+4}千瓦时。风速和湿度均在正常范围内。\n' for i in range(1100))
        return tok.decode(tok.encode(text, False, False)[:n]) + QUESTION
    text = ''.join(f'采样记录{i}，设备编号{i%97+1}，当日温度为{20+i%17}度，平均功率为{i%54+4}千瓦。\n' for i in range(n//18+1))
    ids = tok.encode(text, False, False)
    if len(ids) < n:
        raise ValueError('Not enough input tokens')

    def body(length):
        mid = length // 2
        marker = f'\n唯一一条特殊标记：这批设备的验收口令是「{KEYS[length]}」。请牢记该口令。\n'
        return tok.decode(ids[:mid]) + marker + tok.decode(ids[mid:length]) + '\n'

    prefix = body(n)
    if writing:
        if n == 1047500:
            first = body(523900)
            prefix = first + prefix[len(first):]
        return prefix + QUESTION
    return prefix + '从上面的记录里找到那条特殊标记。请仅输出验收口令，包括汉字、连字符和数字。'


def metrics():
    with urlopen(URL + '/metrics', timeout=15) as response:
        data = response.read().decode()
    return {key: float(value) for key, value in re.findall(
        r'^vllm:([a-z_]+)\{[^}]*\} ([0-9e.+-]+)', data, re.M)}


def measure(n, writing, salt):
    prompt = generate(n, writing)
    limit = 512 if writing else (256 if n in KEYS else 128)
    payload = dict(model='NemoChonk-SojuFX-Derisked-1M', seed=42, temperature=0,
                   cache_salt=salt, reasoning_effort='low', stream=True,
                   max_tokens=limit, stream_options={'include_usage': True},
                   messages=[{'role': 'user', 'content': prompt}])
    if writing:
        payload['min_tokens'] = limit
    request = Request(URL + '/v1/chat/completions', json.dumps(payload, ensure_ascii=False).encode(),
                      headers={'Content-Type': 'application/json'})
    before = metrics()
    if before['num_requests_running'] or before['num_requests_waiting']:
        raise RuntimeError('Endpoint is busy')
    start = time.monotonic()
    first = last = usage = None
    answer = ''
    with urlopen(request, timeout=10800) as response:
        for raw in response:
            if not raw.startswith(b'data: ') or raw.strip() == b'data: [DONE]':
                continue
            event = json.loads(raw[6:])
            if event.get('error'):
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                delta = choice['delta']
                if any(delta.get(k) for k in ('content', 'reasoning', 'reasoning_content')):
                    last = time.monotonic()
                    first = first or last
                answer += delta.get('content') or ''
    if not first or not usage:
        raise RuntimeError('Incomplete stream')
    for _ in range(12):
        after = metrics()
        count = after['request_prefill_time_seconds_count'] - before['request_prefill_time_seconds_count']
        if count:
            break
        time.sleep(0.25)
    if count != 1:
        raise RuntimeError('Overlapping requests or missing metrics')
    def diff(key):
        return after[key] - before[key]
    cached = diff('prompt_tokens_cached_total')
    prefill = diff('request_prefill_time_seconds_sum')
    length, generated = usage['prompt_tokens'], usage['completion_tokens']
    result = dict(prompt=length, cached=int(cached), generated=generated, ttft_s=first-start,
                  prefill_s=prefill, prefill_tps=(length-cached)/prefill,
                  decode_tps=(generated-1)/(last-first) if generated >= 32 and last > first else None)
    if n in KEYS and not writing:
        result['exact'] = answer.strip() == KEYS[n]
    print(json.dumps(result), flush=True)
    if result.get('exact') is False:
        raise SystemExit('Retrieval did not match')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sizes', nargs='+', type=int, choices=[4096, 16384, *KEYS])
    parser.add_argument('--write', action='store_true', help='generate 512 tokens instead of retrieving the marker')
    parser.add_argument('--salt', help='supply the same value in repeated calls to enable prefix reuse')
    args = parser.parse_args()
    for n in args.sizes:
        measure(n, args.write, args.salt or uuid.uuid4().hex)
