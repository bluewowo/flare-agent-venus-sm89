"""Populate Flare's timing estimates for optional snapshots before LAN admission."""
import time
import bench

def prime():
    t0 = time.monotonic()
    for n in (192,448,960,1984,3008,4016,5056,7168):
        prompt = f'Z{n}' + ' red green blue yellow' * (n//4) + '\nAnswer briefly.'
        r = bench.chat(prompt, 6, seed=177)
        if not r['out'] or r.get('finish') not in ('stop', 'length'):
            raise RuntimeError(f'prefix warm-up did not complete for {n}')
    print(f'primed in {time.monotonic()-t0:.3f} seconds', flush=True)

if __name__ == '__main__':
    prime()
