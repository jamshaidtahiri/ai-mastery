# A rate limit: a token bucket. It holds up to `size` tokens and refills at `rate` a second; each call takes one.
class Bucket:
    def __init__(self, size, rate, now):
        self.size, self.rate, self.tokens, self.t = size, rate, size, now
    def take(self, now):
        self.tokens = min(self.size, self.tokens + (now - self.t) * self.rate); self.t = now
        if self.tokens >= 1:
            self.tokens -= 1; return True
        return False
b = Bucket(3, 1 / 600, now=0.0)                       # 3 orders at once, then one every 10 minutes
asked = [b.take(k * 0.01) for k in range(50)]         # a stuck loop asks 50 times in half a second
print("passed:", sum(asked), "of 50;  ten minutes later:", b.take(600.5), "; a second after that:", b.take(601.5))
