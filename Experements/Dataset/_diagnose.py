import json, collections, io, sys

path = r"D:\NSU\4k\Dataset\emotion_dataset_generator\data_full\stories.jsonl"
raw = open(path, "rb").read()
print("file size bytes:", len(raw))

# 1. locate invalid UTF-8 bytes (absolute offsets)
def find_invalid(data):
    bad = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b < 0x80:
            i += 1
        elif b < 0xC0:
            bad.append(i); i += 1
        elif b < 0xE0:
            if i+1 < n and 0x80 <= data[i+1] < 0xC0:
                i += 2
            else:
                bad.append(i); i += 1
        elif b < 0xF0:
            if i+2 < n and 0x80 <= data[i+1] < 0xC0 and 0x80 <= data[i+2] < 0xC0:
                i += 3
            else:
                bad.append(i); i += 1
        elif b < 0xF8:
            if i+3 < n and all(0x80 <= data[i+j] < 0xC0 for j in (1,2,3)):
                i += 4
            else:
                bad.append(i); i += 1
        else:
            bad.append(i); i += 1
    return bad

bad = find_invalid(raw)
print("invalid utf8 bytes found:", len(bad))
for pos in bad[:20]:
    lo = max(0, pos-40); hi = min(len(raw), pos+40)
    print("  offset %d: ...%r..." % (pos, raw[lo:hi]))

# 2. decode with replace, split lines, check duplicates / parse errors
text = raw.decode("utf-8", errors="replace")
lines = [l for l in text.split("\n") if l.strip()]
print("total lines:", len(lines))

ids = collections.Counter()
parse_errors = 0
replace_lines = 0
combos = collections.Counter()
for l in lines:
    if "\ufffd" in l:
        replace_lines += 1
    try:
        r = json.loads(l)
        ids[r.get("id")] += 1
        combos[(r.get("emotion"), r.get("topic"))] += 1
    except Exception:
        parse_errors += 1

dups = {k: v for k, v in ids.items() if v > 1}
print("parse errors:", parse_errors)
print("lines containing replacement char (corrupt):", replace_lines)
print("duplicate ids:", len(dups))
for k, v in list(dups.items())[:10]:
    print("  dup", k, "x", v)
# per-combo counts that are not multiples of 12
badc = {k: v for k, v in combos.items() if v > 12}
print("combos with >12 stories:", len(badc))
for k, v in list(badc.items())[:10]:
    print("  ", k, v)
