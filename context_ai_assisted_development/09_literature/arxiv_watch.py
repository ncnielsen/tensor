#!/usr/bin/env python3
"""Weekly literature watch: new arXiv papers relevant to the package, as a Markdown digest.

    python3 arxiv_watch.py [DAYS]        (default 7; writes digest_YYYY-MM-DD.md next to this file)

Queries the arXiv API for recent papers in gr-qc, astro-ph.HE and physics.comp-ph whose title or abstract
matches numerical-relativity keywords, ranks them by how many topic keywords they hit, skips papers listed
in an earlier digest (seen.txt), and writes title, authors, link, matched topics and the first sentences
of the abstract. Triage (adopt / watch / skip) is done afterwards, see README.md.
"""
import datetime as dt
import pathlib
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = pathlib.Path(__file__).resolve().parent
ATOM = "{http://www.w3.org/2005/Atom}"
# a paper must hit one of these to be considered at all
CORE = ["numerical relativity", "numerical-relativity", "3+1", "bssn", "z4c", "ccz4", "generalized harmonic",
        "moving puncture", "puncture", "apparent horizon", "binary black hole", "binary neutron star",
        "gravitational waveform", "cauchy-characteristic", "grmhd", "general-relativistic magnetohydrodynamic",
        "boson star", "mesh refinement", "discontinuous galerkin", "spectral method", "gpu", "exascale"]
# topics, for ranking and for the digest
TOPICS = {
    "formulations": ["bssn", "z4c", "ccz4", "generalized harmonic", "constraint damping", "hyperbolic", "gauge"],
    "black holes": ["binary black hole", "puncture", "apparent horizon", "excision", "merger", "ringdown", "quasinormal"],
    "waveforms": ["waveform", "psi4", "cauchy-characteristic", "extrapolation", "memory", "surrogate"],
    "neutron stars": ["neutron star", "tov", "equation of state", "hydrodynamics", "grmhd", "neutrino", "kilonova", "ejecta"],
    "numerics": ["mesh refinement", "amr", "discontinuous galerkin", "finite volume", "finite difference", "spectral",
                 "reconstruction", "riemann solver", "time integration", "boundary condition"],
    "computing": ["gpu", "cuda", "hip", "exascale", "performance", "scaling", "task-based", "reproducib"],
    "fields and cosmology": ["boson star", "scalar field", "proca", "superradiance", "cosmolog", "inflation", "modified gravity",
                             "gauss-bonnet", "dark matter"],
    "initial data": ["initial data", "elliptic", "conformal thin sandwich", "xcts", "bowen-york"],
}
CATEGORIES = ["gr-qc", "astro-ph.HE", "physics.comp-ph"]


def fetch(days):
    query = "(" + " OR ".join(f"cat:{c}" for c in CATEGORIES) + ") AND (" + " OR ".join(f'abs:"{k}"' for k in CORE if " " in k or "-" in k) + " OR abs:numerical)"
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": query, "sortBy": "submittedDate", "sortOrder": "descending", "max_results": 300})
    req = urllib.request.Request(url, headers={"User-Agent": "arxiv-watch/1.0 (literature digest)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        root = ET.fromstring(r.read())
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    out = []
    for e in root.findall(f"{ATOM}entry"):
        published = dt.datetime.fromisoformat(e.findtext(f"{ATOM}published").replace("Z", "+00:00"))
        if published < since:
            continue
        title = " ".join(e.findtext(f"{ATOM}title").split())
        abstract = " ".join(e.findtext(f"{ATOM}summary").split())
        arxiv_id = e.findtext(f"{ATOM}id").rsplit("/", 1)[-1]
        authors = [a.findtext(f"{ATOM}name") for a in e.findall(f"{ATOM}author")]
        out.append((arxiv_id, title, authors, abstract, published.date()))
    return out


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    seen_file = HERE / "seen.txt"
    seen = set(seen_file.read_text().split()) if seen_file.exists() else set()
    papers = fetch(days)
    rows = []
    for arxiv_id, title, authors, abstract, date in papers:
        base = arxiv_id.split("v")[0]
        if base in seen:
            continue
        text = (title + " " + abstract).lower()
        if not any(k in text for k in CORE):
            continue
        topics = [t for t, ks in TOPICS.items() if any(k in text for k in ks)]
        hits = sum(sum(k in text for k in ks) for ks in TOPICS.values())
        rows.append((hits, base, title, authors, abstract, date, topics))
    rows.sort(key=lambda r: -r[0])
    today = dt.date.today().isoformat()
    lines = [f"# Literature digest {today} (last {days} days, {len(rows)} papers)", "",
             "Triage each: **adopt** (propose a roadmap item), **watch**, or **skip**; see README.md.", ""]
    for hits, base, title, authors, abstract, date, topics in rows:
        who = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        first = ". ".join(abstract.split(". ")[:2]).rstrip(".") + "."
        lines += [f"## [{title}](https://arxiv.org/abs/{base})", f"{who} — {date} — topics: {', '.join(topics) or '—'}", "", first, ""]
    (HERE / f"digest_{today}.md").write_text("\n".join(lines))
    with seen_file.open("a") as f:
        for r in rows:
            f.write(r[1] + "\n")
    print(f"digest_{today}.md: {len(rows)} papers")
    time.sleep(0)


if __name__ == "__main__":
    main()
