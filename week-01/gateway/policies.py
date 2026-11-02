"""韧性策略：单进程内按模型独立限流，以及带抖动的指数退避。"""

import math
import random
import threading
import time
from collections import defaultdict, deque

from gateway.errors import GatewayError


class ModelLimiter:
    """每个公开 model 独立一个滑动窗口；多进程部署时需改为共享存储。"""

    def __init__(self, limits, window_seconds=60, clock=time.monotonic):
        self.limits = limits
        self.window = window_seconds
        self.clock = clock
        self.buckets = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, model):
        # 判断与登记必须在同一把锁内，否则并发请求可能同时通过最后一个名额。
        with self.lock:
            now = self.clock()
            bucket = self.buckets[model]
            # 队列只保留窗口内的请求，最早的一项决定下一个名额何时释放。
            while bucket and bucket[0] <= now - self.window:
                bucket.popleft()
            if len(bucket) >= self.limits[model]:
                delay = max(1, math.ceil(bucket[0] + self.window - now))
                raise GatewayError(
                    "RATE_LIMITED", "该模型请求过于频繁，请稍后重试。", 429, retry_after=delay
                )
            bucket.append(now)


def retry_delay(base: float, retry_index: int, retry_after: float | None = None) -> float:
    """第 1 次重试的 index 为 0；等待按指数增长，并加少量随机抖动避免集中重试。"""
    exponential = base * (2**retry_index)
    # 同时尊重上游 Retry-After；将其限制在 60 秒，避免单次等待失控。
    return max(exponential + random.uniform(0, exponential * 0.2), min(retry_after or 0, 60))
