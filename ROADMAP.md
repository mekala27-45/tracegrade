# Roadmap

Follow up work, in value order:

1. Per field normalization policy for float tolerance, date formats, and
   volatile field ignores, declared in the golden trace and hashed into
   the report configuration.
2. Nested state diff with paths, plus array matching by a declared stable
   key so one insertion does not cascade through index based diffs.
3. Multi task aggregation that pools at task level instead of run level,
   so clustered repeat runs do not read as independent trials.
4. Optional argument weights for required versus optional fields, with
   binary turn pass kept separate from graded partial credit.
5. A banded alignment mode for very long traces, with the band width in
   the configuration hash.
