"""FiftyOne plugin: find unlabeled images that look like the ones your model gets wrong.

Select a few failure samples in the App, run "Find look-alikes of failures", and the current view
is replaced by the closest samples, most similar first, tagged for labeling.
"""

import fiftyone.operators as foo
import fiftyone.operators.types as types


def _name(params, key, default):
    """A field or tag name: the form default when not given, None when cleared."""
    value = params.get(key, default)
    return (value or "").strip() or None


class FindFailureLookalikes(foo.Operator):
    @property
    def config(self):
        return foo.OperatorConfig(
            name="find_failure_lookalikes",
            label="Find look-alikes of failures",
            description="Rank samples by CLIP similarity to the selected failures",
            icon="/assets/icon.svg",
            dynamic=True,
        )

    def resolve_input(self, ctx):
        inputs = types.Object()
        # Our own pool choice rather than ctx.target_view(): that one offers "selected samples",
        # which here are the failures themselves and are never returned.
        choice = types.RadioGroup()
        choice.add_choice("view", label="Current view", description="Search the samples shown now")
        choice.add_choice("dataset", label="Whole dataset")
        inputs.enum("search_in", choice.values(), default="view", label="Search in", view=choice)

        n = len(ctx.selected)
        if n:
            inputs.view("examples", types.Notice(
                label=f"Searching for look-alikes of the {n} selected sample(s)."))
        else:
            inputs.view("examples", types.Warning(
                label="No samples selected: select a few failures in the grid, or describe them below."))

        inputs.str("looks_like", label="Looks like (optional)",
                   description="Steer toward a description, e.g. 'a school bus at night'. "
                               "Separate several with ';'.")
        inputs.str("not_like", label="Not like (optional)",
                   description="Steer away from a description, e.g. 'a city bus'.")
        inputs.int("k", label="How many results", default=50, min=1, required=True)
        inputs.bool("per_example", label="Search around each failure separately", default=False,
                    description="Rank by the closest example instead of the mean, so failures that "
                                "look different from each other each get their own neighbours.")
        inputs.bool("dedup", label="Skip near-duplicates", default=False)
        inputs.str("tag", label="Tag results", default="to_label",
                   description="Leave empty to skip tagging.")
        inputs.str("embeddings_field", label="Embeddings field", default="clip_embeddings",
                   description="CLIP ViT-B/32 vectors are stored here the first time, then reused.")
        inputs.str("score_field", label="Score field", default="failure_search_score",
                   description="Leave empty to skip storing scores.")

        if not n and not (ctx.params.get("looks_like") or "").strip():
            inputs.view("need_input", types.Error(label="Select samples or fill in 'Looks like'."))
        return types.Property(inputs, view=types.View(label="Find look-alikes of failures"))

    def execute(self, ctx):
        from clip_failure_search.fiftyone_utils import find_lookalikes

        p = ctx.params
        view, hits = find_lookalikes(
            ctx.dataset if ctx.params.get("search_in") == "dataset" else ctx.view,
            list(ctx.selected),
            k=int(p.get("k") or 50),
            looks_like=p.get("looks_like") or "",
            not_like=p.get("not_like") or "",
            per_example=bool(p.get("per_example")),
            dedup=0.95 if p.get("dedup") else None,
            embeddings_field=p.get("embeddings_field") or "clip_embeddings",
            tag=_name(p, "tag", "to_label"),
            score_field=_name(p, "score_field", "failure_search_score"),
        )
        ctx.ops.clear_selected_samples()
        ctx.ops.set_view(view=view)
        ctx.ops.notify(f"{len(hits)} look-alikes, most similar first", variant="success")
        return {"count": len(hits)}


def register(p):
    p.register(FindFailureLookalikes)
