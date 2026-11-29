# Incident triage task

You are working in `/workspace`. The long context in the first user message contains many `INCIDENT` lines.

1. Collect every incident whose `severity` is `critical` **or** whose `service` is `payments`.
2. Call `write_file` with:
   - `path`: `/workspace/out/incidents.json`
   - `content`: a JSON array of the matching incident ids, sorted lexicographically, with no extra text.
3. Call `submit` with `{"count": <number of ids>, "ids": [<the same sorted ids>]}`.

Do not call any other tool. Do not write prose before the `submit` call.
