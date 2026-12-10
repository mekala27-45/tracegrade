# Contributing

Run the tests before sending a change:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Scoring changes need a scoring version bump and a README update in the same
change. Add a test that fails before the change and passes after it.
