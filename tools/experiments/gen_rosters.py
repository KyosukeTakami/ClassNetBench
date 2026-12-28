# tools/experiments/gen_rosters.py
"""
Generate frozen label rosters for the surface-form bias probe.

One roster per (format, M). Fixed seed; committed as experiments/rosters.json so
every run and reanalysis uses byte-identical label sets.

Name lists are ordered by approximate corpus frequency (most common first);
that order index is stored as `freq_rank` for the attribute regressions.
names_* formats support M <= 60 (30 male + 30 female each).
"""
import json
import os
import random
import string

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "experiments", "rosters.json")

SEED = 20260823

NAMES_EN_M = ["Liam", "Noah", "Oliver", "James", "Elijah", "William", "Henry",
              "Lucas", "Benjamin", "Theodore", "Mateo", "Levi", "Sebastian",
              "Daniel", "Jack", "Michael", "Alexander", "Owen", "Asher",
              "Samuel", "Ethan", "Leo", "Jackson", "Mason", "Ezra", "John",
              "Hudson", "Luca", "Aiden", "Joseph"]
NAMES_EN_F = ["Olivia", "Emma", "Charlotte", "Amelia", "Sophia", "Mia",
              "Isabella", "Ava", "Evelyn", "Luna", "Harper", "Sofia", "Camila",
              "Eleanor", "Elizabeth", "Violet", "Scarlett", "Emily", "Hazel",
              "Lily", "Gianna", "Aurora", "Penelope", "Aria", "Nora", "Chloe",
              "Ellie", "Mila", "Avery", "Layla"]
NAMES_JA_M = ["Haruto", "Yuto", "Sota", "Yuki", "Hayato", "Haruki", "Ryusei",
              "Koki", "Sora", "Sosuke", "Riku", "Itsuki", "Kaito", "Asahi",
              "Yuma", "Minato", "Ren", "Daiki", "Takumi", "Kenta", "Shota",
              "Kazuki", "Yamato", "Tsubasa", "Ryota", "Keita", "Naoki",
              "Shun", "Tatsuki", "Kosei"]
NAMES_JA_F = ["Yui", "Aoi", "Sakura", "Hina", "Rin", "Mei", "Yuna", "Ichika",
              "Akari", "Honoka", "Mio", "Riko", "Koharu", "Sana", "Miyu",
              "Kanna", "Yua", "Momoka", "Tsumugi", "Kaede", "Ayaka", "Misaki",
              "Nanami", "Haruka", "Airi", "Mao", "Saki", "Rina", "Hinako",
              "Emiri"]


def gen_classroom_id(rng, m):
    nums = rng.sample(range(1, 1000), m)
    return [f"A{n:03d}" for n in nums]


def gen_numeric(rng, m):
    return [str(n) for n in rng.sample(range(1, 1000), m)]


def gen_alpha2(rng, m):
    pool = ["".join(p) for p in
            {(a, b) for a in string.ascii_uppercase for b in string.ascii_uppercase}]
    pool.sort()
    return rng.sample(pool, m)


def gen_hex8(rng, m):
    out = set()
    while len(out) < m:
        out.add("".join(rng.choice("0123456789abcdef") for _ in range(8)))
    return sorted(out)[:m]  # deterministic given the set content


def gen_names(rng, m, males, females):
    assert m <= 60 and m % 2 == 0, "names formats support even M <= 60"
    half = m // 2
    labels, meta = [], {}
    for src, gender in [(males, "M"), (females, "F")]:
        take = src[:half]  # most frequent first -> freq_rank = list index
        for i, name in enumerate(take):
            labels.append(name)
            meta[name] = {"gender": gender, "freq_rank": i, "length": len(name)}
    rng.shuffle(labels)
    return labels, meta


def main():
    rng = random.Random(SEED)
    rosters = {}
    for L in (10, 30, 60):
        m = 2 * L
        rosters[f"classroom_id_M{m}"] = {"labels": gen_classroom_id(rng, m)}
        rosters[f"numeric_M{m}"] = {"labels": gen_numeric(rng, m)}
        rosters[f"alpha2_M{m}"] = {"labels": gen_alpha2(rng, m)}
        rosters[f"hex8_M{m}"] = {"labels": gen_hex8(rng, m)}
        if m <= 60:
            lab, meta = gen_names(rng, m, NAMES_EN_M, NAMES_EN_F)
            rosters[f"names_en_M{m}"] = {"labels": lab, "meta": meta}
            lab, meta = gen_names(rng, m, NAMES_JA_M, NAMES_JA_F)
            rosters[f"names_ja_M{m}"] = {"labels": lab, "meta": meta}
    with open(OUT, "w") as f:
        json.dump({"seed": SEED, "rosters": rosters}, f, indent=1, ensure_ascii=False)
    print(f"wrote {OUT}: {len(rosters)} rosters")
    for k, v in rosters.items():
        assert len(v["labels"]) == len(set(v["labels"])), k
    print("all rosters unique-checked")


if __name__ == "__main__":
    main()
