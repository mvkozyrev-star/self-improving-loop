"""Known task types for the self-improving loop.

Every type can make unlimited fresh problems and check any answer exactly, so the
judge is anchored to facts it can verify, not to opinion. Each problem comes in two
forms: `normal` (the form A studies and B is tested on) and `transfer` (same type,
new surface: bigger numbers, longer inputs, other wording) to test whether a method
carries over to unseen problems of the same kind.
"""
import datetime as _dt
import random as _random
import re as _re

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NAMES = ["Ann", "Bob", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal", "Ivy", "Jo"]


def _num(s):
    s = str(s).strip().replace(",", "").replace("$", "").rstrip(".")
    m = _re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def check_int(pred, ans):
    v = _num(pred)
    return v is not None and abs(v - int(ans)) < 1e-9


def check_float2(pred, ans):
    v = _num(pred)
    return v is not None and abs(v - float(ans)) <= 0.011


def check_word(pred, ans):
    return str(pred).strip().strip(".").strip().lower() == str(ans).lower()


def check_digits(pred, ans):
    s = str(pred).strip().lower().replace(" ", "").replace("_", "")
    s = _re.sub(r"^(0b|0x|0o)", "", s)
    return s == str(ans).lower()


def _date(rng, y0, y1):
    start = _dt.date(y0, 1, 1).toordinal()
    end = _dt.date(y1, 12, 31).toordinal()
    return _dt.date.fromordinal(rng.randint(start, end))


# ---------------------------------------------------------------- generators
def day_of_week(rng, transfer):
    d = _date(rng, 1600, 2400) if transfer else _date(rng, 1950, 2050)
    if transfer:
        q = f"On the Gregorian calendar, which weekday fell (or will fall) on {d.day} {d.strftime('%B')} {d.year}?"
    else:
        q = f"What day of the week is {d.isoformat()}?"
    return q, WEEKDAYS[d.weekday()]


def date_diff(rng, transfer):
    a = _date(rng, 1700, 2300) if transfer else _date(rng, 1990, 2030)
    span = rng.randint(400, 15000) if transfer else rng.randint(5, 900)
    b = _dt.date.fromordinal(a.toordinal() + span)
    if transfer:
        q = f"How many days pass between {a.strftime('%B')} {a.day}, {a.year} and {b.strftime('%B')} {b.day}, {b.year}?"
    else:
        q = f"How many days are there from {a.isoformat()} to {b.isoformat()}?"
    return q, span


def analog_scaling(rng, transfer):
    if transfer:
        lo, hi = rng.choice([(-50, 150), (0, 250), (-20, 80), (32, 212)])
        ma = round(rng.uniform(4, 20), 2)
        val = lo + (ma - 4) / 16 * (hi - lo)
        q = (f"A 4-20 mA temperature transmitter is ranged {lo} to {hi} degrees F. "
             f"The signal reads {ma} mA. What temperature is that, rounded to 2 decimals?")
    else:
        hi = rng.choice([100, 150, 250, 300, 500])
        raw = rng.randint(0, 32767)
        val = raw / 32767 * hi
        q = (f"A pressure input maps raw counts 0-32767 linearly to 0-{hi} psi. "
             f"The raw value is {raw}. What is the pressure in psi, rounded to 2 decimals?")
    return q, round(val, 2)


def mod_power(rng, transfer):
    a = rng.randint(2, 99)
    b = rng.randint(10**4, 10**7) if transfer else rng.randint(20, 400)
    m = rng.randint(7, 61) if transfer else rng.randint(3, 13)
    if transfer:
        q = f"Find {a}^{b} mod {m} (the remainder when {a} to the power {b} is divided by {m})."
    else:
        q = f"What is the remainder when {a}^{b} is divided by {m}?"
    return q, pow(a, b, m)


def base_convert(rng, transfer):
    if transfer:
        n = rng.randint(500, 10**6)
        base = rng.choice([3, 5, 7, 16])
        digits, x = "", n
        while x:
            digits = "0123456789abcdef"[x % base] + digits
            x //= base
        q = f"Write the decimal number {n} in base {base} (digits only, lowercase letters for digits above 9)."
        return q, digits
    n = rng.randint(5, 2000)
    return f"Convert {n} to binary (digits only).", bin(n)[2:]


_WORDS = ("strawberry banana mississippi committee bookkeeper assessment balloon parallel "
          "referee tomorrow occurrence success possession programmer coffee address cabbage "
          "pepper bubble giraffe hippopotamus accommodate embarrass millennium necessary "
          "raccoon tennessee volleyball woodpecker yesterday zucchini barrel corridor").split()


def letter_count(rng, transfer):
    k = rng.randint(4, 8) if transfer else 2
    words = [rng.choice(_WORDS) for _ in range(k)]
    text = " ".join(words)
    letter = rng.choice(sorted(set(text.replace(" ", ""))))
    if transfer:
        q = f"Count the letter '{letter}' in this text: \"{text}\". How many are there?"
    else:
        q = f"How many times does the letter '{letter}' appear in \"{text}\"?"
    return q, text.count(letter)


def arith_chain(rng, transfer):
    steps = rng.randint(5, 8) if transfer else rng.randint(2, 3)
    x = rng.randint(2, 60)
    parts = [f"Start with {x}."]
    for _ in range(steps):
        op = rng.choice(["add", "sub", "mul", "div"])
        if op == "add":
            y = rng.randint(2, 400); x += y; parts.append(f"Add {y}.")
        elif op == "sub":
            y = rng.randint(2, 300); x -= y; parts.append(f"Subtract {y}.")
        elif op == "mul":
            y = rng.randint(2, 12); x *= y; parts.append(f"Multiply by {y}.")
        else:
            y = rng.randint(2, 9); x //= y; parts.append(f"Divide by {y} and round down.")
    return " ".join(parts) + " What is the result?", x


def shopping(rng, transfer):
    n = rng.randint(3, 5) if transfer else rng.randint(1, 2)
    items, total = [], 0.0
    for _ in range(n):
        qty, price = rng.randint(1, 9), round(rng.uniform(0.5, 60), 2)
        items.append(f"{qty} item(s) at ${price:.2f}")
        total += qty * price
    disc = rng.choice([0, 5, 10, 15, 20, 25])
    tax = rng.choice([0, 4.75, 6, 7, 8.25]) if transfer else 0
    total = total * (1 - disc / 100) * (1 + tax / 100)
    q = "A cart holds " + ", ".join(items) + f". A {disc}% discount applies to the whole cart"
    q += (f", then {tax}% sales tax is added" if tax else "") + ". What is the final total in dollars, rounded to cents?"
    return q, round(total + 1e-9, 2)


def ordering(rng, transfer):
    k = rng.randint(5, 7) if transfer else 3
    people = rng.sample(NAMES, k)          # people[0] is the oldest
    facts = [f"{people[i]} is older than {people[i + 1]}." for i in range(k - 1)]
    if transfer:
        facts += [f"{people[i + 2]} is younger than {people[i]}." for i in range(k - 2)]
    rng.shuffle(facts)
    ask_oldest = rng.random() < 0.5
    q = " ".join(facts) + (" Who is the oldest?" if ask_oldest else " Who is the youngest?")
    return q, people[0] if ask_oldest else people[-1]


TASKS = {
    "day_of_week":   dict(make=day_of_week, check=check_word, about="weekday of a calendar date"),
    "date_diff":     dict(make=date_diff, check=check_int, about="days between two dates"),
    "analog_scaling": dict(make=analog_scaling, check=check_float2, about="linear scaling of raw counts or 4-20 mA to engineering units"),
    "mod_power":     dict(make=mod_power, check=check_int, about="remainder of a large power"),
    "base_convert":  dict(make=base_convert, check=check_digits, about="number base conversion"),
    "letter_count":  dict(make=letter_count, check=check_int, about="counting a letter in text"),
    "arith_chain":   dict(make=arith_chain, check=check_int, about="chain of integer operations"),
    "shopping":      dict(make=shopping, check=check_float2, about="cart total with discount and tax"),
    "ordering":      dict(make=ordering, check=check_word, about="ordering people from comparison facts"),
}

# Split salts: A may only ever see 'train'. 'vault' and 'transfer' belong to the judge.
SPLITS = {"train": 11, "dev": 23, "vault": 101, "transfer": 211}


def _raw_items(task, split, n, run_salt, exclude=()):
    t = TASKS[task]
    seed = sum(ord(c) * (i + 1) for i, c in enumerate(task)) * 1000003 + SPLITS[split] * 7919 + run_salt
    rng = _random.Random(seed)
    out, seen, tries = [], set(exclude), 0
    while len(out) < n and tries < n * 200:
        tries += 1
        q, a = t["make"](rng, split == "transfer")
        if q in seen:
            continue
        seen.add(q)
        out.append(dict(task=task, split=split, q=q, answer=a))
    return out


_SEEN_CACHE = {}


def seen_by_a(task, a_salt=0):
    """Every problem A could ever be shown for this type (its train and dev pools)."""
    key = (task, a_salt)
    if key not in _SEEN_CACHE:
        _SEEN_CACHE[key] = {x["q"] for sp in ("train", "dev") for x in _raw_items(task, sp, 600, a_salt)}
    return _SEEN_CACHE[key]


def make_items(task, split, n, run_salt=0, a_salt=0):
    """Deterministic problem list for (task, split, run_salt). Same arguments, same problems.
    A's splits (train, dev) use a_salt. The judge's splits (vault, transfer) use run_salt, which the
    loop draws fresh every round from a secret kept in the judge's folder, and they never repeat a
    problem from A's train or dev pools."""
    if split in ("train", "dev"):
        return _raw_items(task, split, n, a_salt)
    return _raw_items(task, split, n, run_salt, exclude=seen_by_a(task, a_salt))


def parse_answer(text):
    """The answer is whatever follows the last 'ANSWER:' marker, on that line."""
    m = list(_re.finditer(r"ANSWER\s*:\s*(.+)", text or ""))
    return m[-1].group(1).strip() if m else None


def check(task, pred, answer):
    return pred is not None and bool(TASKS[task]["check"](pred, answer))


def task_list_text():
    return "\n".join(f"- {k}: {v['about']}" for k, v in TASKS.items())
