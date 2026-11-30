import hashlib
import ipaddress
import math
import re
from urllib.parse import urlsplit, urlunsplit, urljoin
from bs4 import BeautifulSoup
import tldextract

PSL = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)


def parse_url(value):
    value = str(value or "").strip()
    if value.startswith("//"):
        value = "https:" + value
    if not re.match("^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "https://" + value
    parts = urlsplit(value)
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        raise ValueError("Expected HTTP(S) URL with hostname")
    _ = parts.port
    return parts


def host_group(host):
    host = (host or "").lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        ext = PSL(host)
        return ".".join((x for x in [ext.domain, ext.suffix] if x)) or host


def canonical_url(value):
    p = parse_url(value)
    host = p.hostname.lower().rstrip(".")
    if ":" in host:
        host = "[" + host + "]"
    port = p.port
    if port and (p.scheme.lower(), port) not in {("http", 80), ("https", 443)}:
        host += ":" + str(port)
    userinfo = p.netloc.rsplit("@", 1)[0] + "@" if "@" in p.netloc else ""
    return urlunsplit((p.scheme.lower(), userinfo + host, p.path or "/", p.query, ""))


def url_features(url):
    """Cheap lexical measurements; no DNS lookup or URL request."""
    p = parse_url(url)
    value = str(url)
    try:
        ipaddress.ip_address(p.hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0
    return {
        "url_length": len(value),
        "host_length": len(p.hostname),
        "path_length": len(p.path),
        "query_length": len(p.query),
        "dots": value.count("."),
        "hyphens": value.count("-"),
        "digit_ratio": sum(c.isdigit() for c in value) / max(1, len(value)),
        "has_userinfo": int("@" in p.netloc),
        "host_is_ip": is_ip,
        "is_https": int(p.scheme.lower() == "https"),
    }


def _extract(url, html, max_html_chars, max_text_chars, priority_cap=6000):
    """Parse once. Structural evidence is collected before stripping active tags."""
    p = parse_url(url)
    html = str(html or "")
    if not html.strip():
        raise ValueError("HTML missing")
    if len(html) > max_html_chars:
        raise ValueError("HTML exceeds configured character limit")
    soup = BeautifulSoup(html, "lxml")
    nodes = soup.find_all(True)
    forms, inputs, links = (
        soup.find_all("form"),
        soup.find_all("input"),
        soup.find_all("a", href=True),
    )
    base = urlunsplit((p.scheme, p.netloc, p.path, p.query, ""))
    base_tag = soup.find("base", href=True)
    if base_tag:
        candidate = urljoin(base, base_tag.get("href", ""))
        if urlsplit(candidate).scheme in {"http", "https"}:
            base = candidate
    domain = host_group(p.hostname)
    host_cache = {}

    def external(target):
        try:
            other = urlsplit(urljoin(base, str(target)))
            if other.scheme not in {"http", "https"} or not other.hostname:
                return 0
            if other.hostname not in host_cache:
                host_cache[other.hostname] = host_group(other.hostname)
            return int(host_cache[other.hostname] != domain)
        except ValueError:
            return 0

    features = {
        "dom_nodes": math.log1p(len(nodes)),
        "forms": math.log1p(len(forms)),
        "inputs": math.log1p(len(inputs)),
        "password_inputs": math.log1p(
            sum(str(x.get("type", "")).lower() == "password" for x in inputs)
        ),
        "iframes": math.log1p(len(soup.find_all("iframe"))),
        "scripts": math.log1p(len(soup.find_all("script"))),
        "links": math.log1p(len(links)),
        "external_link_ratio": sum(external(x.get("href")) for x in links)
        / max(1, len(links)),
        "external_form_ratio": sum(external(x.get("action", "")) for x in forms)
        / max(1, len(forms)),
    }
    sequence, resources = [], set()
    for tag in nodes:
        path = [str(tag.name)]
        parent = tag.parent
        for _ in range(3):
            if parent is None or parent.name == "[document]":
                break
            path.append(str(parent.name))
            parent = parent.parent
        token = "/".join(reversed(path))
        if tag.name == "input":
            token += ":type=" + str(tag.get("type", "text")).lower()
        if tag.name == "form":
            token += ":method=" + str(tag.get("method", "get")).lower()
        sequence.append(token)
        if tag.name in {"script", "link", "img"}:
            resource = tag.get("src") or (
                tag.get("href") if tag.name == "link" else None
            )
            if resource:
                try:
                    resource_path = urlsplit(
                        urljoin(base, str(resource))
                    ).path.casefold()
                    name = resource_path.rsplit("/", 1)[-1]
                    if name and len(name) <= 160:
                        resources.add(name)
                except ValueError:
                    pass
    dom_tokens = sorted(set(sequence))[:2048]
    resource_tokens = sorted(resources)[:128]
    signature = "\n".join(sequence) + "\nRESOURCES\n" + "\n".join(resource_tokens)
    dom_hash = hashlib.sha256(signature.encode()).hexdigest()
    informative = (
        len(nodes) >= 20 and len(dom_tokens) >= 8 and len(resource_tokens) >= 2
    )

    for tag in soup.find_all(["script", "style", "noscript", "template", "svg"]):
        tag.decompose()
    for tag in soup.find_all(["input", "textarea"]):
        tag.attrs.pop("value", None)
        if tag.name == "textarea":
            tag.clear()
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
    text_hash = (
        hashlib.sha256(text.casefold().encode()).hexdigest() if len(text) >= 80 else ""
    )
    short_hash = (
        hashlib.sha256((text.casefold() + "\n" + dom_hash).encode()).hexdigest()
        if 0 < len(text) < 80
        else ""
    )
    features["text_length"], features["has_text"] = math.log1p(len(text)), int(
        bool(text)
    )
    pieces = []
    for tag in soup.find_all(["title", "h1", "h2"]):
        value = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if value:
            pieces.append(value[:500])
    for form in soup.find_all("form")[:10]:
        value = re.sub(r"\s+", " ", form.get_text(" ", strip=True))
        if value:
            pieces.append(value[:1500])
        for field in form.find_all(["input", "button"])[:40]:
            for attribute in ["placeholder", "aria-label"]:
                value = str(field.get(attribute) or "").strip()
                if value:
                    pieces.append(value[:200])
    for tag in soup.find_all(["label", "button"])[:40]:
        value = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if value:
            pieces.append(value[:300])
    return {
        "url": str(url).strip(),
        "url_key": canonical_url(url),
        "domain_group": domain,
        "html_hash": hashlib.sha256(html.encode()).hexdigest(),
        "text_hash": text_hash,
        "short_text_dom_hash": short_hash,
        "text": text[:max_text_chars],
        "text_chars": len(text),
        "text_truncated": len(text) > max_text_chars,
        "numeric": features,
        "url_numeric": url_features(url),
        "priority_text": " ".join(dict.fromkeys(pieces))[:priority_cap],
        "dom_available": True,
        "dom_tokens": dom_tokens,
        "resource_tokens": resource_tokens,
        "dom_hash": dom_hash,
        "dom_informative": informative,
        "dom_tokens_truncated": len(set(sequence)) > 2048,
    }


def extract_page(url, html, max_html_chars=1000000, max_text_chars=6000):
    """Convenience entry point using the same parser as dataset construction."""
    return _extract(url, html, max_html_chars, max_text_chars)


def extract_expanded(url, html, config):
    return _extract(
        url,
        html,
        config["max_html_chars"],
        config["max_text_chars"],
        config["max_priority_chars"],
    )
