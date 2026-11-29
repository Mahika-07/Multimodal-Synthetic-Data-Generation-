"""Dataset specification: which column is the label / sensitive attribute and how columns are typed.

Everything except the column roles has a sensible automatic default, but every automatic decision can be
overridden:

>>> spec = DatasetSpec(label="outcome", sensitive="group",
...                    categorical=["region", "code"], numerical=["age", "income"],
...                    ordinal={"education": ["school", "college", "graduate"]})

``label`` and ``sensitive`` are both optional.  Internally a missing one is replaced by a constant sentinel
column (see :meth:`DatasetSpec.resolved`) so one model implementation serves every case; the sentinel never
appears in generated output and metrics that need the missing role are reported as *not applicable*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .exceptions import SpecError

LABEL_SENTINEL = "__label__"
SENSITIVE_SENTINEL = "__sensitive__"


@dataclass
class DatasetSpec:
    """Describes a table: the label, the sensitive attribute and optional column-type overrides.

    Everything except the column roles is inferred automatically, and every automatic decision can be overridden.
    ``label`` and ``sensitive`` are both optional: without a label the generator is target-free and utility
    metrics are not applicable; without a sensitive attribute the fairness mechanisms are unavailable and fairness
    metrics are not applicable.

    Attributes:
        name: Dataset name used in reports. If it equals one of the original benchmark names (``adult``,
            ``compas``, ``german``, ``cirrhosis``, ``heart``) it also selects that dataset's preset for
            the adaptive latent noise when ``privacy.target_sigma`` / ``privacy.k`` are ``None``.
        label: Target column, or ``None`` for target-free generation. Classification vs regression is detected.
        sensitive: Sensitive-attribute column (any number of groups), or ``None``.
        categorical: Columns forced to one-hot categorical (e.g. integer codes).
        numerical: Columns forced to continuous numeric (at least 90% of their values must parse as numbers).
        ordinal: ``{column: [levels in increasing order]}``; values outside the declared levels raise at fit time.
        ordinal_columns: Ordinal columns whose level order is inferred from the data (numeric order if possible,
            else lexicographic).
        structural_missing_groups: ``{indicator_name: [columns]}`` describing block-structured missingness.
            Informational only: it is stored and serialised with the spec but does not change profiling,
            preprocessing or the model.
        min_group_count: Sensitive groups with fewer held-out rows are excluded from fairness gaps (and listed).
        positive_label: Favourable / event class for classification fairness metrics (default: the largest class
            value).
        domain_constraints: ``{column: (low, high)}`` hard numeric bounds (``None`` = open end). They replace the
            data-derived range used to clip decoded values and are used by the validity checks.
        label_is_dummy: Internal. Set by :meth:`resolved` when the label role is a sentinel column.
        sensitive_is_dummy: Internal. Set by :meth:`resolved` when the sensitive role is a sentinel column.

    Raises:
        SpecError: On construction, if roles clash (same column as label and sensitive, a role column with a type
            override, a column listed under two types) or an override has the wrong shape.

    Example:
        >>> spec = DatasetSpec(label="outcome", sensitive="group", categorical=["region_code"],
        ...                    ordinal={"education": ["school", "college", "graduate"]})
        >>> spec.has_label, spec.has_sensitive
        (True, True)
    """

    name: str = "dataset"
    label: str | None = None
    sensitive: str | None = None
    categorical: list = field(default_factory=list)
    numerical: list = field(default_factory=list)
    ordinal: dict = field(default_factory=dict)
    ordinal_columns: list = field(default_factory=list)
    structural_missing_groups: dict = field(default_factory=dict)
    min_group_count: int = 15
    positive_label: Any = None
    domain_constraints: dict = field(default_factory=dict)
    label_is_dummy: bool = False
    sensitive_is_dummy: bool = False

    def __post_init__(self):
        if self.label_is_dummy or self.sensitive_is_dummy:
            return
        self.validate_roles()

    # ------------------------------------------------------------------ validation
    def validate_roles(self) -> None:
        """Check role/type consistency (called on construction).

        Raises:
            SpecError: If the spec is inconsistent.
        """
        if self.label is not None and self.label == self.sensitive:
            raise SpecError("label and sensitive must be different columns")
        if self.min_group_count < 1:
            raise SpecError("min_group_count must be >= 1")
        for nm, v in (
            ("categorical", self.categorical),
            ("numerical", self.numerical),
            ("ordinal_columns", self.ordinal_columns),
        ):
            if isinstance(v, str):
                raise SpecError(f"DatasetSpec.{nm} must be a list of column names, not a single string {v!r}")
        if not isinstance(self.ordinal, dict):
            raise SpecError("DatasetSpec.ordinal must be a dict {column: [ordered levels]}")
        for c, levels in self.ordinal.items():
            if not isinstance(levels, (list, tuple)) or len(levels) < 2 or len(set(map(str, levels))) != len(levels):
                raise SpecError(f"ordinal[{c!r}] must list >= 2 distinct levels in increasing order")
        groups = {
            "categorical": set(self.categorical),
            "numerical": set(self.numerical),
            "ordinal": set(self.ordinal) | set(self.ordinal_columns),
        }
        names = list(groups)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                both = groups[a] & groups[b]
                if both:
                    raise SpecError(f"columns {sorted(both)} are listed as both {a} and {b}")
        roles = {c for c in (self.label, self.sensitive) if c is not None}
        clash = roles & (groups["categorical"] | groups["numerical"] | groups["ordinal"])
        if clash:
            raise SpecError(f"label/sensitive columns {sorted(clash)} cannot also be given a feature type override")

    def validate_against(self, columns) -> None:
        """Check that every column named in the spec exists in ``columns``.

        Raises:
            SpecError: Naming the missing column and listing available ones.
        """
        cols = set(map(str, columns))
        named = {
            "label": [self.label],
            "sensitive": [self.sensitive],
            "categorical": self.categorical,
            "numerical": self.numerical,
            "ordinal": list(self.ordinal) + list(self.ordinal_columns),
            "domain_constraints": list(self.domain_constraints),
        }
        for role, names in named.items():
            for c in names:
                if c is not None and c not in cols and c not in (LABEL_SENTINEL, SENSITIVE_SENTINEL):
                    raise SpecError(
                        f"DatasetSpec.{role} refers to column {c!r}, which is not in the data. "
                        f"Available columns: {sorted(cols)[:30]}"
                    )

    # ------------------------------------------------------------------ roles
    @property
    def has_label(self) -> bool:
        """True if a real (non-sentinel) label column is declared."""
        return self.label is not None and not self.label_is_dummy

    @property
    def has_sensitive(self) -> bool:
        """True if a real (non-sentinel) sensitive column is declared."""
        return self.sensitive is not None and not self.sensitive_is_dummy

    def resolved(self) -> DatasetSpec:
        """Spec used internally: a missing label / sensitive column becomes a constant sentinel column."""
        import copy

        r = copy.deepcopy(self)
        if r.label is None:
            r.label, r.label_is_dummy = LABEL_SENTINEL, True
        if r.sensitive is None:
            r.sensitive, r.sensitive_is_dummy = SENSITIVE_SENTINEL, True
        return r

    def sentinel_columns(self) -> list:
        """Names of internal sentinel columns of a resolved spec (never present in outputs)."""
        return [c for c, d in ((self.label, self.label_is_dummy), (self.sensitive, self.sensitive_is_dummy)) if d]

    def ordinal_levels(self, col: str) -> list | None:
        """Explicit level order for ``col`` (None if the order should be inferred from the data)."""
        return list(self.ordinal[col]) if col in self.ordinal else None

    @property
    def all_ordinal(self) -> list:
        """All ordinal columns (explicit levels first), without duplicates."""
        return list(dict.fromkeys(list(self.ordinal) + list(self.ordinal_columns)))

    # ------------------------------------------------------------------ (de)serialisation
    def to_dict(self) -> dict:
        """JSON-serialisable representation (inverse of :meth:`from_dict`)."""
        return {
            "name": self.name,
            "label": self.label,
            "sensitive": self.sensitive,
            "categorical": list(self.categorical),
            "numerical": list(self.numerical),
            "ordinal": {k: list(v) for k, v in self.ordinal.items()},
            "ordinal_columns": list(self.ordinal_columns),
            "structural_missing_groups": dict(self.structural_missing_groups),
            "min_group_count": self.min_group_count,
            "positive_label": self.positive_label,
            "domain_constraints": {k: list(v) for k, v in self.domain_constraints.items()},
            "label_is_dummy": self.label_is_dummy,
            "sensitive_is_dummy": self.sensitive_is_dummy,
        }

    @classmethod
    def from_dict(cls, d: dict) -> DatasetSpec:
        """Rebuild a spec from :meth:`to_dict` output."""
        d = dict(d)
        d["domain_constraints"] = {k: tuple(v) for k, v in d.get("domain_constraints", {}).items()}
        return cls(**d)
