# aibom-security wiki

Longer-lived write-ups for the project: research summaries, design decisions, standards notes.
Working discussion stays in [issues](https://github.com/RedHatResearch/aibom-security/issues);
once a research issue is done, the polished version lands here and the issue closes with a
link back. Living surveys keep an open hub issue instead; the wiki carries a generated
snapshot of their catalog.

## Pages

| Page | Question it answers |
|---|---|
| [SOTA catalog](SOTA-catalog) | Which fingerprint methods exist for verifying `base_model` claims, and what did we decide about each? |
| [Universal weight interpretation](Universal-weight-interpretation-for-static-tensor-analysis) | Does a universal weight interpreter exist, and how do two arbitrary checkpoints compare? |
| [ProvenanceBench](ProvenanceBench) | How are lineage pairs scored, and what counts as a pass? |

## How this wiki is used

1. File a research issue (use the research issue form).
2. Resolve sub-topics in issue comments.
3. Promote the summary to a wiki page; put the issue number in the page header.
4. Close the issue with a link to the page. Living surveys: the hub issue stays open and the
   catalog snapshot is regenerated at publish time (`sota_render.py --wiki`), never hand-edited.
