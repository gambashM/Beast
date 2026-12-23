"""Generate the long coding workload prompt deterministically.

The long workload is the medium code-review prompt extended with N additional
code units in the same review format, so its length is reproducible and its
content stays coding-oriented. Run:

    python generate_long.py > long-coding.txt   (from the prompts dir)

Determinism: no randomness; output depends only on N (default 12 extra units).
Token count is approximate until measured by the model's tokenizer in M1B.
"""

UNITS = [
    ("LRU cache with TTL", '''
class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.cache = {}
        self.order = []

    def get(self, key):
        if key in self.cache:
            self.order.remove(key)
            self.order.append(key)
            return self.cache[key]
        return None

    def put(self, key, value, ttl=None):
        if key in self.cache:
            self.order.remove(key)
        elif len(self.cache) >= self.capacity:
            oldest = self.order.pop(0)
            del self.cache[oldest]
        self.cache[key] = (value, ttl)
        self.order.append(key)

    def expire(self):
        import time
        now = time.time()
        for k in list(self.cache):
            _, ttl = self.cache[k]
            if ttl and ttl < now:
                del self.cache[k]
                self.order.remove(k)
'''),
    ("Retry wrapper", '''
import time, functools

def retry(times=3, delay=0.1, backoff=2.0, exceptions=(Exception,)):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            d = delay
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times - 1:
                        raise
                    time.sleep(d)
                    d *= backoff
        return wrapper
    return deco
'''),
    ("Rate limiter", '''
import time, threading

class RateLimiter:
    def __init__(self, rate, burst):
        self.rate = rate
        self.burst = burst
        self.tokens = burst
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self, n=1):
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.burst,
                              self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= n:
                self.tokens -= n
                return True
            return False
'''),
    ("Ring buffer", '''
class RingBuffer:
    def __init__(self, n):
        self.n = n
        self.buf = [None] * n
        self.head = 0
        self.size = 0

    def push(self, x):
        self.buf[self.head] = x
        self.head = (self.head + 1) % self.n
        self.size = min(self.size + 1, self.n)

    def items(self):
        start = (self.head - self.size) % self.n
        return [self.buf[(start + i) % self.n] for i in range(self.size)]
'''),
    ("Top-K tracker", '''
import heapq

class TopK:
    def __init__(self, k):
        self.k = k
        self.heap = []
        self.seen = set()

    def add(self, item, score):
        if item in self.seen:
            return
        self.seen.add(item)
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, (score, item))
        elif score > self.heap[0][0]:
            heapq.replace(self.heap, (score, item))

    def top(self):
        return sorted(self.heap, reverse=True)
'''),
    ("CSV reader with schema", '''
import csv

def read_csv(path, schema):
    """schema: dict col -> type ('int','float','str')"""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for lineno, row in enumerate(reader, start=2):
            out = {}
            for col, typ in schema.items():
                raw = row.get(col)
                if raw is None:
                    raise ValueError(f"line {lineno}: missing column {col}")
                out[col] = int(raw) if typ == "int" else \\
                           float(raw) if typ == "float" else raw
            rows.append(out)
    return rows
'''),
    ("Memoizer with maxsize", '''
import functools

def memoize(fn, maxsize=128):
    cache = {}
    order = []

    @functools.wraps(fn)
    def wrapper(*args):
        if args in cache:
            return cache[args]
        result = fn(*args)
        if len(order) >= maxsize:
            del cache[order.pop(0)]
        cache[args] = result
        order.append(args)
        return result
    return wrapper
'''),
    ("Batch processor", '''
def batched(items, n, worker):
    for i in range(0, len(items), n):
        batch = items[i:i + n]
        results = [worker(x) for x in batch]
        yield batch, results

def merge_sorted(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out
'''),
    ("Connection pool", '''
import queue, threading

class Pool:
    def __init__(self, factory, size):
        self.q = queue.Queue(maxsize=size)
        for _ in range(size):
            self.q.put(factory())

    def acquire(self, timeout=None):
        return self.q.get(timeout=timeout)

    def release(self, conn):
        self.q.put(conn)

    def transaction(self, timeout=None):
        conn = self.acquire(timeout)
        try:
            yield conn
        finally:
            self.release(conn)
'''),
    ("Event emitter", '''
class Emitter:
    def __init__(self):
        self.handlers = {}

    def on(self, event, fn):
        self.handlers.setdefault(event, []).append(fn)

    def emit(self, event, *args, **kwargs):
        for fn in self.handlers.get(event, []):
            fn(*args, **kwargs)

    def once(self, event, fn):
        def wrapped(*a, **k):
            self.off(event, wrapped)
            return fn(*a, **k)
        self.on(event, wrapped)
'''),
    ("Segment tree (range min)", '''
class SegTree:
    def __init__(self, arr):
        self.n = len(arr)
        self.t = [float("inf")] * (2 * self.n)
        for i, v in enumerate(arr):
            self.t[self.n + i] = v
        for i in range(self.n - 1, 0, -1):
            self.t[i] = min(self.t[2 * i], self.t[2 * i + 1])

    def update(self, i, v):
        i += self.n
        self.t[i] = v
        i //= 2
        while i:
            self.t[i] = min(self.t[2 * i], self.t[2 * i + 1])
            i //= 2

    def query(self, l, r):
        res = float("inf")
        l += self.n; r += self.n + 1
        while l < r:
            if l & 1:
                res = min(res, self.t[l]); l += 1
            if r & 1:
                r -= 1; res = min(res, self.t[r])
            l //= 2; r //= 2
        return res
'''),
    ("Sliding window max", '''
from collections import deque

def sliding_max(nums, k):
    dq = deque()
    out = []
    for i, v in enumerate(nums):
        while dq and nums[dq[-1]] <= v:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out
'''),
]

HEADER = '''TASK (long, coding): You are the final reviewer before a release branch freeze.
Below is a sequence of {count} independently-submitted code units from the same
repository. For EACH unit, in order:

1. State its intended purpose in one sentence.
2. List every defect (correctness, edge cases, concurrency, performance, API
   misuse) with severity and a concrete failure scenario.
3. Give a minimal patch for each critical defect.
4. Name one test case that would have caught the most severe defect.

Finish with a summary table: unit number | most severe defect | severity |
fixed by patch (yes/no). Be exhaustive; do not skip units even if clean.
'''


def main() -> None:
    import sys
    header = HEADER.format(count=len(UNITS) + 1)
    sys.stdout.write(header)
    sys.stdout.write("\n--- UNIT 1: KVStore with persistence (review this first) ---\n")
    # The medium prompt's KVStore unit, inlined so the long file is standalone.
    from pathlib import Path
    medium = Path(__file__).parent / "medium-coding.txt"
    if medium.is_file():
        text = medium.read_text(encoding="utf-8")
        start = text.find("```python")
        end = text.rfind("```")
        if start != -1 and end > start:
            sys.stdout.write(text[start:end + 3])
    for i, (name, code) in enumerate(UNITS, start=2):
        sys.stdout.write(f"\n--- UNIT {i}: {name} ---\n")
        sys.stdout.write("```python\n")
        sys.stdout.write(code.strip("\n"))
        sys.stdout.write("\n```\n")


if __name__ == "__main__":
    main()