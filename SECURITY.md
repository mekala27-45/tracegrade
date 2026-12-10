# Security

tracegrade reads local JSON files and makes no network calls. Input limits
cap file size, turn count, calls per turn, and nesting depth. Sensitive
looking state values are masked in reports.

Please do not put secrets or personal data in trace files you share. Masking
covers keys that contain secret, token, password, or api key markers. It is
a safety net, not a redaction guarantee.
