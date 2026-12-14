import csv
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

BASE_URL = "https://shop.example.com"
DEFAULT_OUTPUT_FILE = Path("data/sample_access.log")
DEFAULT_LABELS_FILE = Path("data/sample_access.labels.csv")

NORMAL_IPS = [f"192.168.1.{i}" for i in range(10, 35)]
ATTACKER_IPS = [
    "45.33.32.156",
    "185.220.101.4",
    "103.145.13.77",
    "91.240.118.172",
    "194.26.29.113",
]

NORMAL_PATHS = [
    "/",
    "/about",
    "/contact",
    "/login",
    "/products",
    "/products/42",
    "/api/items",
    "/api/health",
    "/static/style.css",
    "/static/app.js",
]

ATTACK_CATEGORIES = {
    "sqli": [
        "/login?user=admin' OR '1'='1--",
        "/items?id=1%20UNION%20SELECT%20username,password%20FROM%20users--",
    ],
    "traversal": ["/download?file=../../../../etc/passwd"],
    "xss": ["/search?q=<script>alert('xss')</script>"],
    "cmd_injection": ["/api/exec?cmd=cat%20/etc/shadow|base64"],
    "sensitive_files": ["/.env", "/.git/config", "/backup.zip", "/config.php"],
    "cms_probe": ["/wp-admin/install.php", "/wp-login.php", "/phpmyadmin/", "/admin"],
}
ALL_ATTACKS = [(p, c) for c, paths in ATTACK_CATEGORIES.items() for p in paths]

NORMAL_UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36",
]

BOT_CLIENT = (
    "66.249.66.1",
    "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
)
MONITOR_IP, MONITOR_UA = "192.168.1.5", "kube-probe/1.27"

# Normal traffic profiles: path -> (mean response size, log-normal sigma)
PATH_PROFILES = {
    "/": (6200, 0.02),
    "/about": (3100, 0.0),
    "/contact": (2400, 0.0),
    "/login": (1900, 0.0),
    "/products": (14500, 0.10),
    "/products/42": (5200, 0.02),
    "/api/items": (2300, 0.35),
    "/api/health": (15, 0.0),
    "/static/style.css": (18342, 0.0),
    "/static/app.js": (52410, 0.0),
}
HTML_PAGES = [p for p in NORMAL_PATHS if not p.startswith(("/static", "/api"))]
BENIGN_SEARCH_TERMS = ["laptop", "shoes", "keyboard", "headphones", "monitor", "chair"]

# Probability of a 304 Not Modified response on repeat requests
CACHE_HIT = {"/static/style.css": 0.9, "/static/app.js": 0.9, "/api/items": 0.3}

# Fixed nginx-style error page sizes
ERR_SIZE = {400: 157, 401: 179, 403: 153, 404: 153, 429: 169, 500: 177, 503: 190}

ENTRY_PAGES = [
    ("/", 45),
    ("/products", 20),
    ("/products/42", 12),
    ("/about", 8),
    ("/login", 10),
    ("/contact", 5),
]
TRANSITIONS = {
    "/": [("/products", 5), ("/about", 2), ("/login", 2), ("/contact", 1)],
    "/products": [("/products/42", 6), ("/", 1), ("/contact", 1), ("/login", 1)],
    "/products/42": [("/products", 4), ("/", 1), ("/contact", 2), ("/login", 1)],
    "/about": [("/", 3), ("/contact", 3), ("/products", 2)],
    "/contact": [("/", 3), ("/products", 2)],
    "/login": [("/", 4), ("/products", 2)],
}

MEAN_SESSION_GAP = 20.0
LOAD_PERIOD = 2400.0
CONTINUE_PROB = 0.65
MAX_PAGES = 8
BOT_SESSION_PROB = 0.03
HEALTH_INTERVAL = 30.0

# Attack profiles: category -> (HTTP status codes, weights)
ATTACK_STATUS = {
    "sqli": ([500, 403, 400, 404, 200], [35, 25, 20, 15, 5]),
    "traversal": ([400, 404, 403, 500], [40, 30, 20, 10]),
    "xss": ([200, 400, 403, 404], [30, 30, 20, 20]),
    "cmd_injection": ([404, 403, 500], [60, 30, 10]),
    "sensitive_files": ([404, 403], [80, 20]),
    "cms_probe": ([404, 403], [90, 10]),
    "bruteforce": ([401, 429], [95, 5]),
}
SQLI_SUFFIXES = [
    "%20AND%201=1",
    "%20AND%201=2",
    "'",
    "%20OR%20SLEEP(5)--",
    "%20UNION%20SELECT%20NULL,NULL--",
    "%20ORDER%20BY%205--",
]
ATTACK_KINDS = [
    ("scanner", 25),
    ("sqli", 20),
    ("probe", 25),
    ("bruteforce", 20),
    ("stealth", 10),
]
BURST_LEN = {
    "scanner": (8, 40),
    "sqli": (6, 25),
    "probe": (3, 12),
    "bruteforce": (10, 40),
    "stealth": (1, 3),
}


def _pick(options):
    items, weights = zip(*options)
    return random.choices(items, weights)[0]


def _size(mean: float, sigma: float) -> int:
    if sigma == 0:
        return int(mean)
    return max(1, int(mean * random.lognormvariate(-(sigma ** 2) / 2, sigma)))


def _think() -> float:
    return random.lognormvariate(1.9, 0.7)


def _event(t, ip, method, path, status, size, ua, referer="-", label=0, kind="normal"):
    return {
        "t": t,
        "ip": ip,
        "method": method,
        "path": path,
        "status": status,
        "size": size,
        "ua": ua,
        "referer": referer,
        "label": label,
        "kind": kind,
    }


def _external_ips(k: int) -> list[str]:
    return [
        f"{random.choice([79, 86, 89, 109, 188])}.{random.randint(1, 254)}."
        f"{random.randint(1, 254)}.{random.randint(1, 254)}"
        for _ in range(k)
    ]


def _render_normal_path(template: str) -> str:
    """Expand template routes into varied, realistic URLs."""
    if template == "/products/42":
        return f"/products/{random.randint(1, 250)}"
    if template == "/products" and random.random() < 0.35:
        return f"/products?page={random.randint(1, 5)}"
    if template == "/api/items" and random.random() < 0.4:
        return f"/api/items?limit={random.choice([10, 20, 50])}&page={random.randint(1, 4)}"
    return template


def _normal_session(client, t0, cache):
    """Simulate a browsing session with pages, static assets, caching, and forms."""
    ip, ua = client
    events = []

    def add(t, method, path, status, size, referer):
        events.append(_event(t, ip, method, path, status, size, ua, referer))

    def get(t, template, referer):
        mean, sigma = PATH_PROFILES[template]
        actual_path = _render_normal_path(template)
        if (ip, template) in cache and random.random() < CACHE_HIT.get(template, 0):
            add(t, "GET", actual_path, 304, 0, referer)
        else:
            add(t, "GET", actual_path, 200, _size(mean, sigma), referer)
            if template in CACHE_HIT:
                cache.add((ip, template))
        return actual_path

    t = t0
    page = _pick(ENTRY_PAGES)
    prev = "https://www.google.com/" if page == "/" and random.random() < 0.3 else "-"

    for visit in range(MAX_PAGES):
        actual_page = get(t, page, prev)
        url = BASE_URL + actual_page

        if visit == 0 and random.random() < 0.25:
            add(t + random.uniform(0.3, 0.8), "GET", "/favicon.ico", 404, ERR_SIZE[404], url)

        off = t
        for asset in ("/static/style.css", "/static/app.js"):
            if (ip, asset) in cache and random.random() > 0.25:
                continue
            off += random.uniform(0.02, 0.3)
            get(off, asset, url)

        if page in ("/products", "/products/42") and random.random() < 0.6:
            off += random.uniform(0.2, 1.5)
            get(off, "/api/items", url)
        if page == "/products" and random.random() < 0.15:
            term = random.choice(BENIGN_SEARCH_TERMS)
            add(t + random.uniform(1.0, 4.0), "GET", f"/search?q={term}", 200, _size(4800, 0.15), url)
        if page == "/products/42" and random.random() < 0.05:
            add(t + _think(), "POST", "/api/items", 201, _size(120, 0.2), url)

        if page == "/login" and random.random() < 0.6:
            t_post = t + _think()
            if random.random() < 0.85:
                add(t_post, "POST", "/login", 302, 0, url)
                t, prev, page = t_post + 0.05, url, "/"
                continue
            add(t_post, "POST", "/login", 401, ERR_SIZE[401], url)
            t = t_post
        if page == "/contact" and random.random() < 0.4:
            t += _think()
            add(t, "POST", "/contact", 200, 1600, url)

        if random.random() > CONTINUE_PROB:
            break
        t += _think()
        prev = url
        page = _pick(TRANSITIONS[page])
    return events


def _bot_session(t0):
    """Simulate a benign search engine crawler."""
    ip, ua = BOT_CLIENT
    events = [_event(t0, ip, "GET", "/robots.txt", 200, 68, ua, kind="benign_bot")]
    t = t0
    for page in random.sample(HTML_PAGES, k=random.randint(2, 5)):
        t += random.uniform(1, 4)
        actual_page = _render_normal_path(page)
        events.append(
            _event(t, ip, "GET", actual_page, 200, _size(*PATH_PROFILES[page]), ua, kind="benign_bot")
        )
    return events


def _health_events(t_end):
    """Simulate periodic healthcheck probes."""
    events, t = [], random.uniform(0, HEALTH_INTERVAL)
    while t <= t_end:
        down = random.random() < 0.005
        events.append(
            _event(
                t,
                MONITOR_IP,
                "GET",
                "/api/health",
                503 if down else 200,
                ERR_SIZE[503] if down else 15,
                MONITOR_UA,
                kind="healthcheck",
            )
        )
        t += HEALTH_INTERVAL + random.uniform(-0.5, 0.5)
    return events


def _generate_normal(n_target):
    if n_target <= 0:
        return []
    clients = [(ip, random.choice(NORMAL_UAS)) for ip in NORMAL_IPS + _external_ips(35)]
    weights = [random.lognormvariate(0, 0.8) for _ in clients]
    phase = random.uniform(0, 2 * math.pi)
    cache, events, t = set(), [], 0.0

    while len(events) < n_target * 1.3 + 20:
        rate = (1 + 0.5 * math.sin(2 * math.pi * t / LOAD_PERIOD + phase)) / MEAN_SESSION_GAP
        t += random.expovariate(rate)
        if random.random() < BOT_SESSION_PROB:
            events += _bot_session(t)
        else:
            events += _normal_session(random.choices(clients, weights)[0], t, cache)

    events += _health_events(max(e["t"] for e in events))
    events.sort(key=lambda e: e["t"])
    return events[:n_target]


def _attack_burst(kind, limit, t0):
    n = min(limit, random.randint(*BURST_LEN[kind]))
    ip = random.choice(ATTACKER_IPS)
    events, t = [], t0

    def add(method, path, category, ua, referer="-", status=None):
        if status is None:
            statuses, weights = ATTACK_STATUS[category]
            status = random.choices(statuses, weights)[0]
        size = ERR_SIZE.get(status) or _size(3000, 0.3)
        events.append(_event(t, ip, method, path, status, size, ua, referer, label=1, kind=kind))

    if kind == "scanner":
        pool = random.sample(ALL_ATTACKS, len(ALL_ATTACKS))
        for i in range(n):
            path, cat = pool[i % len(pool)]
            add("GET" if random.random() < 0.85 else "POST", path, cat, "Nikto/2.1.6")
            t += random.uniform(0.1, 1.2)
    elif kind == "sqli":
        for _ in range(n):
            if random.random() < 0.2:
                path = random.choice(ATTACK_CATEGORIES["sqli"])
            else:
                path = "/items?id=1" + random.choice(SQLI_SUFFIXES)
            add("GET" if random.random() < 0.9 else "POST", path, "sqli", "sqlmap/1.7.11")
            t += random.uniform(0.3, 2.0)
    elif kind == "probe":
        pool = ATTACK_CATEGORIES["sensitive_files"] + ATTACK_CATEGORIES["cms_probe"]
        for _ in range(n):
            path = random.choice(pool)
            cat = "sensitive_files" if path in ATTACK_CATEGORIES["sensitive_files"] else "cms_probe"
            add("GET" if random.random() < 0.9 else "POST", path, cat, "python-requests/2.31.0")
            t += random.uniform(1, 10)
    elif kind == "bruteforce":
        ua = random.choice(NORMAL_UAS)
        for i in range(n):
            last_ok = i == n - 1 and random.random() < 0.25
            add(
                "POST",
                "/login",
                "bruteforce",
                ua,
                referer=BASE_URL + "/login",
                status=302 if last_ok else None,
            )
            if last_ok:
                events[-1]["size"] = 0
            t += random.uniform(0.4, 3.0)
    else:
        ua = random.choice(NORMAL_UAS)
        for _ in range(n):
            cat = random.choice(["sqli", "traversal", "xss"])
            add("GET", random.choice(ATTACK_CATEGORIES[cat]), cat, ua)
            t += random.uniform(20, 120)
    return events


def _attack_events(n, span):
    events = []
    while len(events) < n:
        kind = _pick(ATTACK_KINDS)
        events += _attack_burst(kind, n - len(events), random.uniform(0, span))
    return events


def generate_logs(
    output_file: str | Path = DEFAULT_OUTPUT_FILE,
    num_lines: int = 1000,
    attack_ratio: float = 0.05,
    labels_file: Optional[str | Path] = None,
    seed: Optional[int] = None,
) -> int:
    """Generate synthetic Nginx/Apache Combined Log Format entries."""
    if seed is not None:
        random.seed(seed)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_attack = round(num_lines * attack_ratio)
    normal = _generate_normal(num_lines - n_attack)
    span = max((e["t"] for e in normal), default=60.0)
    events = sorted(normal + _attack_events(n_attack, span), key=lambda e: e["t"])

    max_t = max((e["t"] for e in events), default=0.0)
    start = datetime.now(timezone.utc) - timedelta(seconds=max_t + 60)

    with open(output_path, "w", encoding="utf-8") as f:
        for e in events:
            ts = (start + timedelta(seconds=e["t"])).strftime("%d/%b/%Y:%H:%M:%S +0000")
            f.write(
                f'{e["ip"]} - - [{ts}] "{e["method"]} {e["path"]} HTTP/1.1" '
                f'{e["status"]} {e["size"]} "{e["referer"]}" "{e["ua"]}"\n'
            )

    if labels_file:
        labels_path = Path(labels_file)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        with open(labels_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["line", "label", "kind"])
            for i, e in enumerate(events, 1):
                w.writerow([i, e["label"], e["kind"]])

    return len(events)


if __name__ == "__main__":
    n = generate_logs(output_file=DEFAULT_OUTPUT_FILE, labels_file=DEFAULT_LABELS_FILE)
    print(f"Generated {n} log entries in {DEFAULT_OUTPUT_FILE} (labels: {DEFAULT_LABELS_FILE})")
