"""
FHIR Response Processor

Converts raw FHIR JSON returned by MCP tool calls into filtered Markdown.

Field filtering is controlled by config/fhir_config.yaml:
  mode: include  → only listed fields are forwarded to the agent
  mode: exclude  → all fields except the listed ones are forwarded
  (resource not in config) → all fields forwarded (default pass-through)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


class FHIRProcessor:
    def __init__(self, config_path: str = "config/fhir_config.yaml") -> None:
        self._config: dict[str, Any] = self._load(config_path)

    # ── config ────────────────────────────────────────────────────────────────

    def _load(self, path: str) -> dict[str, Any]:
        p = Path(path)
        if p.exists():
            with open(p) as f:
                return yaml.safe_load(f) or {}
        return {}

    def _resource_cfg(self, resource_type: str) -> dict[str, Any] | None:
        return self._config.get("resources", {}).get(resource_type)

    # ── field filtering ───────────────────────────────────────────────────────

    def _filter(self, data: dict[str, Any], resource_type: str) -> dict[str, Any]:
        cfg = self._resource_cfg(resource_type)
        if not cfg:
            return data  # no config → pass everything through

        mode = cfg.get("mode", "include")
        fields: set[str] = set(cfg.get("fields", []))

        if mode == "include" and fields:
            # Always keep resourceType and id for context
            keep = fields | {"resourceType", "id"}
            return {k: v for k, v in data.items() if k in keep}
        if mode == "exclude" and fields:
            return {k: v for k, v in data.items() if k not in fields}
        return data

    # ── Markdown formatting ───────────────────────────────────────────────────

    def _fmt(self, value: Any, depth: int = 0) -> str:
        """Recursively format a FHIR value as a compact human-readable string."""
        if value is None:
            return "—"
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            if not value:
                return "—"
            parts = [self._fmt(v, depth) for v in value]
            # Short lists on one line; longer as bullet points
            joined = ", ".join(parts)
            if len(joined) <= 120:
                return joined
            return "\n" + "\n".join(f"{'  ' * (depth + 1)}- {p}" for p in parts)
        if isinstance(value, dict):
            # Common FHIR patterns → compact representation
            if "text" in value:
                return str(value["text"])
            if "coding" in value:
                codings = value["coding"]
                if isinstance(codings, list) and codings:
                    c = codings[0]
                    display = c.get("display") or c.get("code", "")
                    system = c.get("system", "")
                    code = c.get("code", "")
                    suffix = f" ({system.split('/')[-1]}: {code})" if code else ""
                    return f"{display}{suffix}"
            if "value" in value and "unit" in value:
                return f"{value['value']} {value['unit']}"
            if "family" in value or "given" in value:
                # HumanName
                given = " ".join(value.get("given", []))
                family = value.get("family", "")
                prefix = " ".join(value.get("prefix", []))
                parts = [p for p in [prefix, given, family] if p]
                return " ".join(parts)
            if "start" in value or "end" in value:
                start = value.get("start", "")
                end = value.get("end", "")
                if start and end:
                    return f"{start} → {end}"
                return start or end
            # Generic dict → key: value pairs
            indent = "  " * (depth + 1)
            lines = []
            for k, v in value.items():
                lines.append(f"{indent}**{k}:** {self._fmt(v, depth + 1)}")
            return "\n" + "\n".join(lines)
        return str(value)

    def _resource_to_md(self, resource: dict[str, Any]) -> str:
        rtype = resource.get("resourceType", "Resource")
        rid = resource.get("id", "—")
        lines: list[str] = [f"### {rtype} `{rid}`", ""]
        for key, value in resource.items():
            if key in ("resourceType", "id", "meta", "text"):
                continue
            lines.append(f"- **{key}:** {self._fmt(value)}")
        lines.append("")
        return "\n".join(lines)

    # ── public entry-point ────────────────────────────────────────────────────

    def process(self, mcp_result: Any) -> str:
        """
        Accept the raw MCP tool-call result (content block list or string)
        and return filtered Markdown.
        """
        raw_text = self._extract_text(mcp_result)
        if not raw_text:
            return "*No data returned.*"

        try:
            data = json.loads(raw_text)
        except (json.JSONDecodeError, TypeError):
            # Not JSON — return as-is (plain text, error message, etc.)
            return raw_text

        return self._process_data(data)

    # ── private helpers ───────────────────────────────────────────────────────

    def _extract_text(self, result: Any) -> str:
        """Pull the text payload out of various MCP result shapes."""
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        if isinstance(result, list):
            parts: list[str] = []
            for item in result:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(item.get("text", ""))
                elif hasattr(item, "text"):
                    parts.append(item.text)
                elif hasattr(item, "model_dump"):
                    d = item.model_dump()
                    if d.get("type") == "text":
                        parts.append(d.get("text", ""))
            return "\n".join(parts)
        if hasattr(result, "text"):
            return result.text
        return str(result)

    def _process_data(self, data: Any) -> str:
        if isinstance(data, list):
            parts = [self._process_data(item) for item in data if isinstance(item, dict)]
            return "\n---\n".join(parts) if parts else "*Empty list.*"

        if not isinstance(data, dict):
            return str(data)

        rtype = data.get("resourceType", "")

        if rtype == "Bundle":
            return self._process_bundle(data)
        if rtype == "OperationOutcome":
            return self._process_outcome(data)
        if rtype:
            filtered = self._filter(data, rtype)
            return self._resource_to_md(filtered)

        # Generic JSON object
        lines = [f"- **{k}:** {self._fmt(v)}" for k, v in data.items()]
        return "\n".join(lines)

    def _process_bundle(self, bundle: dict[str, Any]) -> str:
        entries = bundle.get("entry", [])
        total = bundle.get("total", len(entries))
        btype = bundle.get("type", "bundle")
        header = f"## Bundle ({btype}, {total} result{'s' if total != 1 else ''})\n"

        if not entries:
            return header + "\n*No entries.*"

        parts = [header]
        for entry in entries:
            resource = entry.get("resource")
            if isinstance(resource, dict):
                rtype = resource.get("resourceType", "")
                filtered = self._filter(resource, rtype) if rtype else resource
                parts.append(self._resource_to_md(filtered))

        return "\n".join(parts)

    def _process_outcome(self, outcome: dict[str, Any]) -> str:
        lines = ["## OperationOutcome"]
        for issue in outcome.get("issue", []):
            severity = issue.get("severity", "")
            code = issue.get("code", "")
            details = issue.get("details", {})
            text = details.get("text", "") if isinstance(details, dict) else ""
            diag = issue.get("diagnostics", "")
            lines.append(f"- **{severity}** [{code}]: {text or diag}")
        return "\n".join(lines)
