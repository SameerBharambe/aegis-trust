#!/usr/bin/env python3
"""Train a Tier 1 sklearn logistic router from audit ledger traces.

The exported JSON file can be loaded by setting ``AEGIS_ROUTER_MODEL_PATH``.
A profile with ``router_type: sklearn_logreg`` then uses this trained router
instead of the heuristic fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.audit_ledger import AuditLedger  # noqa: E402
from aegis_trust.gateway import SklearnLogRegRouter  # noqa: E402


def train_router(
    db_path: str | Path, out_path: str | Path, tenant_id: str | None = None
) -> tuple[dict[str, object], int]:
    source = Path(db_path)
    if not source.exists():
        raise FileNotFoundError(f"Ledger database not found: {source}")
    ledger = AuditLedger(db_path=source)
    try:
        rows = ledger.training_rows(tenant_id=tenant_id)
    finally:
        ledger.close()
    if not rows:
        raise ValueError("No audit rows available for router training")
    router = SklearnLogRegRouter().fit_records(rows)
    key = tenant_id or "default"
    payload = {key: router.to_dict()}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload, len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a Tier 1 sklearn logistic router from audit ledger traces."
    )
    parser.add_argument("--ledger", default="aegis_audit.db", help="Audit SQLite DB path")
    parser.add_argument("--out", default="router_models.json", help="Output JSON path")
    parser.add_argument("--tenant", default="", help="Optional tenant_id filter")
    args = parser.parse_args(argv)
    try:
        payload, row_count = train_router(
            args.ledger, args.out, tenant_id=args.tenant.strip() or None
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Router training error: {exc}", file=sys.stderr)
        return 2
    tenant_key = next(iter(payload))
    print(f"Trained router for {tenant_key} from {row_count} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
