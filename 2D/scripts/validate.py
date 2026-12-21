#!/usr/bin/env python3
"""Validate table coverage and stored collapse provenance for all four sizes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"source"/"packed_hyperbolic_standalone"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--fit", type=Path, default=ROOT/"data"/"collapse_fit.json")
    args = parser.parse_args()
    from packed_hyperbolic.magnetic import SIZES, response_table, fit_collapse
    for size in SIZES:
        rows = response_table(size, args.results)
        print(f"N={size:,}: {len(rows)-1} positive-field rows, "
              f"{rows[0]['n_masses']} masses, {rows[0]['n_sources']} sources")
    actual = fit_collapse(args.results)
    expected = json.loads(args.fit.read_text())
    if expected["inputs"] != actual["inputs"]:
        raise AssertionError("Stored fit input checksums do not match the response tables")
    if not np.allclose([expected[k] for k in ("alpha", "gamma")],
                       [actual[k] for k in ("alpha", "gamma")], rtol=1e-6):
        raise AssertionError("Stored fit is not reproduced by its input tables")
    if args.results is None:
        graph = ROOT/"source"/"packed_hyperbolic_standalone"/"packed_hyperbolic"/"data"/"reference_graph.npz"
        graph_hash = hashlib.sha256(graph.read_bytes()).hexdigest()
        replay_manifest=json.loads((ROOT/"data"/"replays"/"replay_manifest.json").read_text())
        if set(replay_manifest)!={str(size) for size in SIZES}:
            raise AssertionError("Expected replay provenance for all four GIG systems")
        from packed_hyperbolic.layout import REFERENCE_RADIUS, compactify, layered_slots
        full = compactify(REFERENCE_RADIUS)
        if not np.array_equal(layered_slots(full), full.slot_um):
            raise AssertionError("The reference slots differ from the reconstructed layered GIG")
        for size in SIZES:
            for name,digest in replay_manifest[str(size)]["files"].items():
                path=ROOT/"data"/"replays"/name
                if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                    raise AssertionError(f"Replay file checksum mismatch: {name}")
            metadata = json.loads((ROOT/"data"/"replays"/f"fit_metadata_N{size}.json").read_text())
            if metadata["vertices"] != size or metadata["reference_graph_sha256"] != graph_hash:
                raise AssertionError(f"Replay geometry provenance mismatch for N={size}")
            layout = compactify(metadata["radius"])
            if hashlib.sha256(layout.slot_um.astype("<i4").tobytes()).hexdigest() != metadata["slot_sha256"]:
                raise AssertionError(f"Replay wire ordering mismatch for N={size}")
            sources = metadata["source_vertex_ids"]
            if len(sources) != 512 or len(set(sources)) != 512 or not all(0 <= s < size for s in sources):
                raise AssertionError(f"Unexpected replay source sample for N={size}")
            with (ROOT/"data"/"replays"/f"fits_N{size}.csv").open() as stream:
                mass_rows = list(csv.DictReader(stream))
            for row in response_table(size):
                field = float(row["B_nT"])
                batch = [r for r in mass_rows if float(r["B_nT"]) == field]
                if len(batch) != 17 or not all(0 <= float(r["m2_over_J"]) <= 4 for r in batch):
                    raise AssertionError(f"Incomplete mass grid for N={size}, B={field}")
                maximum = max(abs(float(r["R_delta"])) for r in batch)
                if not np.isclose(maximum, float(row["max_abs_R_delta"]), rtol=1e-12, atol=1e-15):
                    raise AssertionError(f"Response table is inconsistent with per-mass fits for N={size}")
            archived = ROOT/"source"/"packed_hyperbolic_standalone"/"packed_hyperbolic"/"data"/f"shift_N{size}.csv"
            replay = ROOT/"data"/"replays"/f"shift_N{size}.csv"
            if archived.read_bytes() != replay.read_bytes():
                raise AssertionError(f"Canonical response is not the complete GIG replay for N={size}")
            base=ROOT/"source"/"packed_hyperbolic_standalone"/"packed_hyperbolic"/"data"
            if (base/f"zero_field_N{size}.csv").read_bytes() != (ROOT/"data"/"replays"/f"zero_field_N{size}.csv").read_bytes():
                raise AssertionError(f"Canonical zero-field table disagrees with replay for N={size}")
    print("All four sizes and the stored fitted collapse are consistent.")


if __name__ == "__main__":
    main()
