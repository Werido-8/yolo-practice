"""Read-only helper: snap an approximate point to local ink structure and report orthogonal arms."""
import sys, cv2, numpy as np
def load(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    return (img < 128)
def arms(ink, x, y, reach=40, gap=0):
    out = {}
    for name, (dx, dy) in {"N": (0,-1), "E": (1,0), "S": (0,1), "W": (-1,0)}.items():
        n = 0
        for k in range(1, reach+1):
            xx, yy = x+dx*k, y+dy*k
            if 0 <= xx < ink.shape[1] and 0 <= yy < ink.shape[0] and ink[yy, xx]:
                n = k
            else:
                break
        out[name] = n
    return out
def snap(ink, x, y, r=9):
    best = None
    for yy in range(y-r, y+r+1):
        for xx in range(x-r, x+r+1):
            if not (0 <= xx < ink.shape[1] and 0 <= yy < ink.shape[0]) or not ink[yy, xx]:
                continue
            a = arms(ink, xx, yy)
            score = sum(1 for v in a.values() if v >= 10)*100 + sum(min(v, 40) for v in a.values()) - abs(xx-x) - abs(yy-y)
            if best is None or score > best[0]:
                best = (score, xx, yy, a)
    return best
if __name__ == "__main__":
    ink = load(sys.argv[1])
    for tok in sys.argv[2:]:
        x, y = map(int, tok.split(","))
        b = snap(ink, x, y)
        print(tok, None if b is None else (b[1], b[2], b[3]))
