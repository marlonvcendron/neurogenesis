"""Build the bibliography used by the paper from the Zotero export.

Zotero overwrites sn-bibliography.bib, so corrections needed for the journal's reference format live in bib-overrides.bib
and replace the exported entries with the same citation key. Writes references.bib (all entries), the
file the .tex files cite. With --cited TEX OUT, writes instead only the entries cited in TEX, for the submission.

Usage (from paper/):
    python3 scripts/make_bib.py
    python3 scripts/make_bib.py --cited sn-article.tex ../paper-submission/references.bib
"""

import re
import sys

ENTRY = re.compile(r"^@\w+\{([^,\s]+),.*?^\}\n?", re.S | re.M)


def entries(path):
    with open(path, encoding="utf-8") as f:
        return {m.group(1): m.group(0).rstrip() + "\n" for m in ENTRY.finditer(f.read())}


def cited_keys(tex_path):
    with open(tex_path, encoding="utf-8") as f:
        tex = f.read()
    keys = []
    for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex):
        keys += [k.strip() for k in m.group(1).split(",") if k.strip()]
    return list(dict.fromkeys(keys))


def main():
    bib = entries("sn-bibliography.bib")
    overrides = entries("bib-overrides.bib")
    unknown = sorted(set(overrides) - set(bib))
    if unknown:
        print("warning: overrides for keys not in the Zotero export:", ", ".join(unknown))
    bib.update(overrides)

    if len(sys.argv) == 4 and sys.argv[1] == "--cited":
        keys = cited_keys(sys.argv[2])
        missing = [k for k in keys if k not in bib]
        if missing:
            sys.exit("error: cited keys missing from the bibliography: " + ", ".join(missing))
        keep, out = sorted(keys, key=str.lower), sys.argv[3]
    else:
        keep, out = sorted(bib, key=str.lower), "references.bib"

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(bib[k] for k in keep))
    print(f"{out}: {len(keep)} entries, {len(set(keep) & set(overrides))} corrected")


if __name__ == "__main__":
    main()
