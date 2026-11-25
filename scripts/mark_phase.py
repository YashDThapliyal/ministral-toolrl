#!/usr/bin/env python3
"""The only allowed editor of phases.json. Usage:
  python scripts/mark_phase.py --status
  python scripts/mark_phase.py --pass 03
"""
import argparse, json, pathlib
P = pathlib.Path(__file__).resolve().parent.parent / "phases.json"

def load():
    return json.loads(P.read_text())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--pass", dest="passed")
    a = ap.parse_args()
    data = load()
    if a.passed:
        ids = [p["id"] for p in data["phases"]]
        if a.passed not in ids:
            raise SystemExit(f"unknown phase {a.passed}")
        idx = ids.index(a.passed)
        if any(not p["passes"] for p in data["phases"][:idx]):
            raise SystemExit("earlier phases are not passing yet")
        data["phases"][idx]["passes"] = True
        P.write_text(json.dumps(data, indent=2) + "\n")
    current = next((p for p in data["phases"] if not p["passes"]), None)
    for p in data["phases"]:
        mark = "x" if p["passes"] else " "
        tag = " (human-run)" if p["human_run"] else ""
        print(f"[{mark}] {p['id']} {p['file']}{tag}")
    print("current:", current["id"] if current else "all done")

if __name__ == "__main__":
    main()
