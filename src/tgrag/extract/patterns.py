"""Regexes for indicators that need no gazetteer."""
import re

CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
TECHNIQUE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
# Vendor-neutral cluster names that may not exist in ATT&CK yet: APT41, UNC2452, TA505, FIN7, Storm-0558, DEV-0537
CLUSTER_RE = re.compile(r"\b(?:APT[ -]?\d{1,3}|UNC[ -]?\d{3,5}|TA[ -]?\d{3}|FIN[ -]?\d{1,2}|"
                        r"Storm-\d{4}|DEV-\d{4}|TEMP\.[A-Z][a-z]+)\b")
