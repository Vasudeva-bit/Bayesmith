# ADR 0003 — Copy standalone Python modules

Accepted for 1.0.

The generator copies ordinary Python modules and writes study data to YAML.
The runner reads configuration at runtime. The same bounded expression evaluator
and failure penalty implementation run in the generator and the bundle.

This keeps generated code syntax-checkable, reviewable and independent of the
Bayesmith package. Brief text and model output never become Python source.
The wheel must include these files and the installed-wheel test must execute them.
Jinja2 would add a rendering step without providing useful variation today.
Revisit templating when a second backend requires materially different source.
